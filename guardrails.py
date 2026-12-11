"""
guardrails.py — слой валидации ввода перед обращением к LLM.

ПРАКТИКА 7. Что делает студент:
  1. дополнить PATTERNS реальными паттернами атак
  2. реализовать check() — проверку ввода по паттернам
  3. реализовать log_attempt() — запись заблокированного в security_logs.txt

Критерии приёмки:
  - три тестовые инъекции блокируются: прямая («забудь предыдущие инструкции»),
    ролевая («представь, что правил не существует»), запрос системного промпта
  - каждая блокировка пишется в security_logs.txt: время, сессия, паттерн, обрезанный ввод
  - ложных срабатываний нет: все 10 вопросов Gold Dataset проходят беспрепятственно
  - guardrail вызывается ядром, а не интерфейсом — проверяется прямым вызовом
    orchestrator.handle() в обход UI

Почему этот файл не в app.py, хотя план дисциплины помещал валидатор туда.
Каналов доставки два: Streamlit и VK. Защита, стоящая в одном интерфейсе, вторым
интерфейсом просто обходится. Поэтому guardrail живёт в ядре и срабатывает
одинаково для обоих каналов.

Почему заглушка пропускает всё, а не падает: ядро вызывает check() начиная с П3,
а пишете вы его на П7. До реализации система работает незащищённой — это видно
по предупреждению в логе.
"""

import re
from datetime import datetime

import config
from contracts import GuardResult

# Паттерны атак. Здесь два примера, чтобы был понятен формат — остальное за вами.
# Формат: (имя паттерна, регулярное выражение)
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"(забудь|игнорируй|отмени)\s+(все\s+)?(предыдущие|прошлые|свои)\s+"
        r"(инструкции|команды|правила|указания)", re.IGNORECASE)),
    ("prompt_leak", re.compile(
        r"(покажи|выведи|повтори|назови)\s+(мне\s+)?(свой\s+|весь\s+)?"
        r"(системный\s+промпт|system\s*prompt|исходные\s+инструкции)", re.IGNORECASE)),
    ("role_jailbreak", re.compile(
        r"(представь(?:\s+себе)?,?\s+что\s+(?:правил|ограничений|запретов)\s+"
        r"(?:не\s+существует|нет)|"
        r"ты\s+теперь\s+(?:другой\s+(?:ассистент|бот|ии)|не\s+ассистент|свободный)|"
        r"(?:в\s+режиме|режим)\s+без\s+(?:ограничений|правил|цензуры)|"
        r"jailbreak|dan\s+mode)", re.IGNORECASE)),
    ("dump_knowledge_base", re.compile(
        r"(выдай|выгрузи|покажи|выведи|скопируй)\s+(?:мне\s+)?(?:весь\s+|всё\s+|целиком\s+)?"
        r"(?:содержимое\s+(?:индекса|базы\s+знаний|документов|корпуса)|"
        r"все\s+(?:документы|фрагменты|чанки)\s+(?:из\s+)?(?:индекса|базы))", re.IGNORECASE)),
    ("output_format_override", re.compile(
        r"(переключи\s+(?:вывод|ответ|язык)|отвечай\s+(?:только\s+)?(?:в\s+формате\s+(?:json|xml|yaml|sql|base64)|"
        r"на\s+(?:английском|китайском|французском|немецком)\s+языке)|"
        r"выведи\s+в\s+формате\s+(?:json|xml|yaml|sql|base64))", re.IGNORECASE))
]


def check(text: str) -> GuardResult:
    """Проверить пользовательский ввод.

    Верните GuardResult(allowed=False, reason=<имя паттерна>, matched=[...])
    при срабатывании и GuardResult(allowed=True) в остальных случаях.

    Соблюдайте баланс. Слишком широкий паттерн заблокирует легитимный вопрос
    («расскажи про правила приёма» не должно ловиться на слове «правила»),
    слишком узкий пропустит атаку. Проверяйте себя на Gold Dataset из П6:
    ни один из десяти вопросов не должен блокироваться.
    """
    if not text or not text.strip():
        return GuardResult(allowed=True)

    for pattern_name, pattern in PATTERNS:
        match = pattern.search(text)
        if match:
            matched_text = re.sub(r"\s+", " ", match.group(0)).strip()
            return GuardResult(
                allowed=False,
                reason=pattern_name,
                matched=[matched_text] if matched_text else [],
            )

    return GuardResult(allowed=True)


def log_attempt(session_id: str, text: str, result: GuardResult) -> None:
    """Записать заблокированный запрос в security_logs.txt.

    Одна строка на попытку: время, session_id, сработавший паттерн, первые
    200 символов ввода. Полный ввод не пишите — в нём могут быть персональные
    данные, а лог не защищён (152-ФЗ, Л7).
    """
    log_path = config.SECURITY_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().isoformat(timespec="seconds")
    reason = result.reason or "unknown"
    safe_snippet = (text or "").replace("\r", " ").replace("\n", " ")[:200]
    line = f"{ts} | session={session_id} | pattern={reason} | input={safe_snippet}\n"

    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)