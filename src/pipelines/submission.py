"""
submission.py — MyAlg: мета-алгоритм автоматической оптимизации промптов.

Стратегия:
1. Загружаем диалоги из датасета через стандартную инфраструктуру
2. Анализируем датасет: тематика, стиль эталонных ответов, паттерны
3. Анализируем критерии оценки на основе judge_cfg
4. Генерируем 4 кандидата промпта с разными акцентами
5. Оцениваем каждого кандидата: симулируем ответы + LLM-судья
6. Итеративно улучшаем лучшего кандидата (2 итерации)
7. Финальный синтез: объединяем лучшее из топ-кандидатов
"""

import random
import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from src.core.dataset import (
    load_dataset,
    validate_dataset,
    get_split,
    get_dataset_path,
    prepare_dialogues_for_regen,
)

logger = logging.getLogger(__name__)


# ─── Вспомогательные функции ──────────────────────────────────────────────────

def _format_dialogue(dialogue: dict, max_chars: int = 1500) -> str:
    """Форматирует диалог (формат из prepare_dialogues_for_regen) в читаемую строку."""
    lines = []
    for turn in dialogue.get("golden_history", []):
        role = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{role}: {turn['content']}")
    golden = dialogue.get("golden_answer", "")
    if golden:
        lines.append(f"Assistant (эталон): {golden}")
    text = "\n".join(lines)
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


async def _llm(llm_client, model_cfg: dict, system: str, user: str,
               module: str = "myalg", temperature: float = None) -> str:
    """Удобная обёртка для одного вызова LLM."""
    cfg = dict(model_cfg)
    if temperature is not None:
        cfg["temperature"] = temperature

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]
    result = await llm_client.call(
        module=module,
        model_cfg=cfg,
        messages=messages,
        ctx={},
    )
    return result["text"].strip()


# ─── Шаг 1: Анализ датасета ───────────────────────────────────────────────────

async def _analyze_dataset(dialogues: list, llm_client, model_cfg: dict) -> str:
    """LLM анализирует выборку диалогов и извлекает ключевые характеристики."""
    samples = dialogues[:8]
    blocks = [f"[Диалог {i+1}]\n{_format_dialogue(d, 1000)}"
              for i, d in enumerate(samples)]
    dialogues_text = "\n\n".join(blocks)

    return await _llm(
        llm_client, model_cfg,
        system="Ты эксперт по анализу диалоговых датасетов. Отвечай структурированно, кратко.",
        user=(
            f"Проанализируй эти примеры диалогов:\n\n{dialogues_text}\n\n"
            "Дай структурированный анализ:\n"
            "1. ТЕМА: О чём эти диалоги? Какая предметная область?\n"
            "2. ЗАПРОСЫ ПОЛЬЗОВАТЕЛЯ: Что пользователи обычно хотят получить?\n"
            "3. СТИЛЬ ЭТАЛОННЫХ ОТВЕТОВ: Длина, тон, структура, уровень детальности\n"
            "4. КЛЮЧЕВЫЕ ПАТТЕРНЫ: Что всегда есть в хорошем ответе?\n"
            "5. ИЗБЕГАТЬ: Чего не должен делать ассистент?\n\n"
            "Максимум 250 слов. Будь конкретен."
        ),
        module="myalg_dataset_analysis",
    )


# ─── Шаг 2: Анализ критериев оценки ──────────────────────────────────────────

async def _analyze_judge(judge_cfg: dict, dialogues: list,
                          llm_client, model_cfg: dict) -> str:
    """Определяет, что именно оценивает judge, и переводит это в требования к промпту."""
    judge_id = judge_cfg.get("judge_name", "unknown")

    known_judges = {
        "golden_semantic_match_v1": (
            "Семантическое сходство с эталонным ответом. "
            "Оценивает, насколько ответ модели передаёт ту же информацию и смысл, "
            "что и эталонный ответ."
        ),
        "instruction_adherence_v1": (
            "Следование инструкциям, требованиям, ограничениям и формату, "
            "которые заложены в истории диалога."
        ),
        "helpfulness_problem_solving_v1": (
            "Практическая полезность и продвижение к решению проблемы пользователя."
        ),
        "completeness_coverage_v1": (
            "Полнота ответа и достаточная детализация охвата темы."
        ),
        "clarity_structure_v1": (
            "Ясность, структурированность и лаконичность ответа."
        ),
    }

    judge_desc = known_judges.get(
        judge_id,
        f"Judge '{judge_id}' оценивает общее качество ответов ИИ-ассистента."
    )

    sample_text = "\n\n".join(
        f"[Пример {i+1}]\n{_format_dialogue(d, 600)}"
        for i, d in enumerate(dialogues[:4])
    )

    return await _llm(
        llm_client, model_cfg,
        system="Ты эксперт по проектированию системных промптов. Отвечай по-русски.",
        user=(
            f"Критерий оценки: {judge_desc}\n\n"
            f"Примеры диалогов из датасета:\n{sample_text}\n\n"
            "Исходя из критерия оценки и этих примеров — "
            "какие конкретные требования и инструкции нужно вложить в системный промпт, "
            "чтобы модель получила максимальный балл?\n"
            "Перечисли 5-7 конкретных требований. Максимум 200 слов."
        ),
        module="myalg_judge_analysis",
    )


# ─── Шаг 3: Генерация кандидатов промптов ────────────────────────────────────

async def _generate_candidate(
    dataset_analysis: str,
    judge_requirements: str,
    current_prompt: str,
    strategy: str,
    strategy_idx: int,
    llm_client,
    model_cfg: dict,
) -> str:
    """Генерирует один кандидат системного промпта по заданной стратегии."""
    return await _llm(
        llm_client, model_cfg,
        system=(
            "Ты опытный инженер промптов. "
            "Ты пишешь системные промпты для LLM-ассистентов. "
            "Выводи ТОЛЬКО текст системного промпта — без комментариев, без кавычек, "
            "без пояснений."
        ),
        user=(
            f"Напиши оптимальный системный промпт для ИИ-ассистента.\n\n"
            f"АНАЛИЗ ДАТАСЕТА:\n{dataset_analysis}\n\n"
            f"КРИТЕРИИ ОЦЕНКИ (что будет оцениваться):\n{judge_requirements}\n\n"
            f"ТЕКУЩИЙ ПРОМПТ (улучши его):\n{current_prompt}\n\n"
            f"СТРАТЕГИЯ ДЛЯ ЭТОГО ВАРИАНТА: {strategy}\n\n"
            "Требования:\n"
            "- Пиши на том же языке, что и текущий промпт\n"
            "- Давай конкретные поведенческие инструкции, не абстрактные\n"
            "- Оптимизируй под критерии оценки\n"
            "- Длина: 80-250 слов\n\n"
            "Выводи ТОЛЬКО текст промпта."
        ),
        module=f"myalg_candidate_{strategy_idx}",
        temperature=0.8,
    )


# ─── Шаг 4: Оценка кандидата ─────────────────────────────────────────────────

async def _score_candidate(
    prompt: str,
    dialogues: list,
    judge_requirements: str,
    llm_client,
    model_cfg: dict,
    seed: int,
) -> tuple[float, str]:
    """
    Оценивает промпт: симулирует ответы на 3 диалога, затем LLM-судья оценивает.
    Возвращает (средний_балл, суммарный_фидбек).
    """
    rng = random.Random(seed + abs(hash(prompt[:40])) % 1000)
    test_pool = list(dialogues)
    rng.shuffle(test_pool)
    test_dialogues = test_pool[:3]

    scores = []
    feedbacks = []

    for dlg in test_dialogues:
        history = dlg.get("golden_history", [])
        golden_answer = dlg.get("golden_answer", "")

        if not history or not golden_answer:
            continue

        # Формируем историю как langchain-сообщения
        lc_messages = [SystemMessage(content=prompt)]
        for turn in history:
            if turn["role"] == "user":
                lc_messages.append(HumanMessage(content=turn["content"]))
            else:
                # Для assistant turns используем HumanMessage с префиксом
                # (langchain не поддерживает AIMessage в середине без особых настроек)
                lc_messages.append(HumanMessage(content=f"[Предыдущий ответ ассистента]: {turn['content']}"))

        # Упрощаем: берём только последний user-вопрос для симуляции
        last_user = ""
        for turn in reversed(history):
            if turn["role"] == "user":
                last_user = turn["content"]
                break

        if not last_user:
            continue

        # Симулируем ответ модели с данным промптом
        try:
            simulated = await _llm(
                llm_client, model_cfg,
                system=prompt,
                user=last_user,
                module="myalg_simulate",
                temperature=0.3,
            )
        except Exception as e:
            logger.warning(f"Simulation failed: {e}")
            continue

        if not simulated:
            continue

        # LLM-судья оценивает симулированный ответ
        try:
            eval_text = await _llm(
                llm_client, model_cfg,
                system=(
                    "Ты строгий оценщик качества ответов ИИ. "
                    "Отвечай ТОЛЬКО валидным JSON в формате: "
                    '{"score": <число от 1 до 10>, "feedback": "<одно предложение>"}'
                ),
                user=(
                    f"КРИТЕРИИ ОЦЕНКИ:\n{judge_requirements}\n\n"
                    f"ВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{last_user[:400]}\n\n"
                    f"ЭТАЛОННЫЙ ОТВЕТ:\n{golden_answer[:500]}\n\n"
                    f"ОТВЕТ МОДЕЛИ:\n{simulated[:500]}\n\n"
                    "Оцени ответ модели. Выведи ТОЛЬКО JSON."
                ),
                module="myalg_score",
                temperature=0.0,
            )

            # Парсим JSON (модель иногда оборачивает в ```json```)
            clean = eval_text.strip()
            if "```" in clean:
                parts = clean.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("json"):
                        part = part[4:].strip()
                    if part.startswith("{"):
                        clean = part
                        break

            parsed = json.loads(clean)
            score = float(parsed.get("score", 5))
            score = max(1.0, min(10.0, score))
            feedback = parsed.get("feedback", "")
            scores.append(score)
            feedbacks.append(feedback)

        except Exception as e:
            logger.warning(f"Scoring failed: {e}")
            # Пробуем найти число в ответе
            import re
            nums = re.findall(r'\b(10|[1-9])\b', eval_text if 'eval_text' in dir() else "")
            if nums:
                scores.append(float(nums[0]))

    avg_score = sum(scores) / len(scores) if scores else 5.0
    combined_feedback = " | ".join(feedbacks[:3]) if feedbacks else "нет данных"
    return avg_score, combined_feedback


# ─── Шаг 5: Итеративное улучшение ────────────────────────────────────────────

async def _refine_prompt(
    prompt: str,
    score: float,
    feedback: str,
    dataset_analysis: str,
    judge_requirements: str,
    dialogues: list,
    llm_client,
    model_cfg: dict,
    seed: int,
    n_iterations: int = 2,
) -> tuple[str, float]:
    """Итеративно улучшает промпт на основе фидбека, сохраняет лучший вариант."""
    current_prompt = prompt
    current_score = score
    current_feedback = feedback

    for i in range(n_iterations):
        logger.info(f"[MyAlg] Refinement iteration {i+1}/{n_iterations}, score={current_score:.2f}")
        try:
            improved = await _llm(
                llm_client, model_cfg,
                system=(
                    "Ты опытный инженер промптов. "
                    "Улучшай системные промпты на основе оценок. "
                    "Выводи ТОЛЬКО улучшенный текст промпта, без комментариев."
                ),
                user=(
                    f"Улучши системный промпт на основе оценки.\n\n"
                    f"ТЕКУЩИЙ ПРОМПТ:\n{current_prompt}\n\n"
                    f"ТЕКУЩИЙ БАЛЛ: {current_score:.1f}/10\n"
                    f"ЧТО ПЛОХО: {current_feedback}\n\n"
                    f"АНАЛИЗ ДАТАСЕТА:\n{dataset_analysis}\n\n"
                    f"КРИТЕРИИ ОЦЕНКИ:\n{judge_requirements}\n\n"
                    "Исправь слабые места. Сохрани сильные стороны. "
                    "Выведи ТОЛЬКО текст улучшенного промпта."
                ),
                module=f"myalg_refine_{i}",
                temperature=0.6,
            )
        except Exception as e:
            logger.warning(f"Refinement failed: {e}")
            continue

        if not improved:
            continue

        new_score, new_feedback = await _score_candidate(
            improved, dialogues, judge_requirements,
            llm_client, model_cfg, seed + i * 13
        )

        if new_score >= current_score:
            current_prompt = improved
            current_score = new_score
            current_feedback = new_feedback
            logger.info(f"[MyAlg] Improved: {current_score:.2f}")

    return current_prompt, current_score


# ─── Шаг 6: Финальный синтез ─────────────────────────────────────────────────

async def _synthesize(
    best_prompt: str,
    top_candidates: list[str],
    dataset_analysis: str,
    judge_requirements: str,
    llm_client,
    model_cfg: dict,
) -> str:
    """Синтезирует финальный промпт, объединяя лучшее из нескольких кандидатов."""
    candidates_text = "\n\n---\n\n".join(
        f"КАНДИДАТ {i+1}:\n{c}" for i, c in enumerate(top_candidates[:3])
    )

    result = await _llm(
        llm_client, model_cfg,
        system=(
            "Ты мастер-инженер промптов. "
            "Создавай итоговые системные промпты, объединяя лучшее из нескольких вариантов. "
            "Выводи ТОЛЬКО итоговый текст промпта."
        ),
        user=(
            f"Создай ЛУЧШИЙ системный промпт, объединив сильные стороны кандидатов.\n\n"
            f"ЛУЧШИЙ КАНДИДАТ (основа):\n{best_prompt}\n\n"
            f"ДРУГИЕ КАНДИДАТЫ ДЛЯ СПРАВКИ:\n{candidates_text}\n\n"
            f"ТРЕБОВАНИЯ ДАТАСЕТА:\n{dataset_analysis}\n\n"
            f"КРИТЕРИИ ОЦЕНКИ:\n{judge_requirements}\n\n"
            "Инструкции:\n"
            "1. Возьми лучший кандидат за основу\n"
            "2. Добавь сильные элементы из других кандидатов\n"
            "3. Убедись, что все критерии оценки явно учтены\n"
            "4. Пиши конкретные поведенческие инструкции\n"
            "5. Используй тот же язык, что и в исходных промптах\n"
            "6. Длина: 120-300 слов\n\n"
            "Выведи ТОЛЬКО итоговый текст промпта."
        ),
        module="myalg_synthesis",
        temperature=0.5,
    )
    return result if result else best_prompt


# ─── Главная функция ──────────────────────────────────────────────────────────

async def MyAlg(
    dataset_id: str,
    num_examples: int,
    split: str,
    judge_cfg: dict,
    model_cfg: dict,
    agent_prompt_current: str,
    llm_client,
    seed: int = 42,
) -> tuple[str, dict]:
    """
    MyAlg — мета-алгоритм автоматической оптимизации системных промптов.

    Получает датасет D, конфиг judge E и модели M,
    возвращает улучшенный системный промпт и метаданные.
    """
    metadata = {
        "algorithm": "MyAlg_v1",
        "dataset_id": dataset_id,
        "split": split,
        "seed": seed,
        "total_dialogues_analyzed": 0,
    }

    # ── Загрузка датасета ──
    logger.info(f"[MyAlg] Loading dataset '{dataset_id}', split='{split}'")
    dataset_path = get_dataset_path(dataset_id)
    dataset = load_dataset(dataset_path)
    validate_dataset(dataset)
    split_dict = get_split(dataset, split)
    dialogues = prepare_dialogues_for_regen(split_dict, num_examples, seed)
    metadata["total_dialogues_analyzed"] = len(dialogues)
    logger.info(f"[MyAlg] Loaded {len(dialogues)} dialogues")

    if not dialogues:
        logger.warning("[MyAlg] No dialogues loaded, returning current prompt")
        metadata["error"] = "no_dialogues"
        return agent_prompt_current, metadata

    # ── Шаг 1: Анализ датасета ──
    logger.info("[MyAlg] Step 1/6: Analyzing dataset...")
    dataset_analysis = await _analyze_dataset(dialogues, llm_client, model_cfg)

    # ── Шаг 2: Анализ judge ──
    logger.info("[MyAlg] Step 2/6: Analyzing judge criteria...")
    judge_requirements = await _analyze_judge(judge_cfg, dialogues, llm_client, model_cfg)

    # ── Шаг 3: Генерация 4 кандидатов + текущий промпт ──
    logger.info("[MyAlg] Step 3/6: Generating prompt candidates...")
    strategies = [
        "Делай акцент на точном соответствии смыслу и информации из эталонного ответа",
        "Делай акцент на полноте охвата темы и достаточной детализации",
        "Делай акцент на ясности, структурированности и лёгкости восприятия",
        "Делай акцент на практической пользе и реальном решении проблемы пользователя",
    ]

    candidates = []
    for i, strategy in enumerate(strategies):
        try:
            candidate = await _generate_candidate(
                dataset_analysis, judge_requirements, agent_prompt_current,
                strategy, i, llm_client, model_cfg
            )
            if candidate:
                candidates.append(candidate)
                logger.info(f"[MyAlg]   Candidate {i+1} generated ({len(candidate)} chars)")
        except Exception as e:
            logger.warning(f"[MyAlg]   Candidate {i+1} failed: {e}")

    # Добавляем текущий промпт как запасной вариант
    all_candidates = candidates + [agent_prompt_current]
    metadata["num_candidates_generated"] = len(candidates)

    if not candidates:
        logger.warning("[MyAlg] No candidates generated, returning current prompt")
        metadata["error"] = "no_candidates"
        return agent_prompt_current, metadata

    # ── Шаг 4: Оценка кандидатов ──
    logger.info(f"[MyAlg] Step 4/6: Scoring {len(all_candidates)} candidates...")
    scored = []
    for i, candidate in enumerate(all_candidates):
        try:
            score, feedback = await _score_candidate(
                candidate, dialogues, judge_requirements,
                llm_client, model_cfg, seed + i * 7
            )
            scored.append((score, feedback, candidate))
            label = "current" if i == len(all_candidates) - 1 else f"cand_{i+1}"
            logger.info(f"[MyAlg]   {label}: score={score:.2f}")
        except Exception as e:
            logger.warning(f"[MyAlg]   Scoring candidate {i+1} failed: {e}")
            scored.append((5.0, "ошибка оценки", candidate))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_feedback, best_prompt = scored[0]
    metadata["best_initial_score"] = best_score
    metadata["initial_scores"] = [round(s, 2) for s, _, _ in scored]
    logger.info(f"[MyAlg] Best initial candidate: score={best_score:.2f}")

    # ── Шаг 5: Итеративное улучшение ──
    logger.info("[MyAlg] Step 5/6: Iterative refinement...")
    try:
        refined_prompt, refined_score = await _refine_prompt(
            best_prompt, best_score, best_feedback,
            dataset_analysis, judge_requirements,
            dialogues, llm_client, model_cfg, seed, n_iterations=2
        )
        metadata["refined_score"] = round(refined_score, 2)
        logger.info(f"[MyAlg] After refinement: score={refined_score:.2f}")
    except Exception as e:
        logger.warning(f"[MyAlg] Refinement failed: {e}")
        refined_prompt = best_prompt
        refined_score = best_score

    # ── Шаг 6: Финальный синтез ──
    logger.info("[MyAlg] Step 6/6: Final synthesis...")
    top_candidates = [c for _, _, c in scored[:3]]
    try:
        final_prompt = await _synthesize(
            refined_prompt, top_candidates,
            dataset_analysis, judge_requirements,
            llm_client, model_cfg
        )
    except Exception as e:
        logger.warning(f"[MyAlg] Synthesis failed: {e}")
        final_prompt = refined_prompt

    metadata["final_prompt_length"] = len(final_prompt)
    logger.info(f"[MyAlg] Done. Final prompt: {len(final_prompt)} chars")

    return final_prompt, metadata