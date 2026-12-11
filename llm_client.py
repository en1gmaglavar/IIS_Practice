"""
llm_client.py — доступ к языковой модели за общим интерфейсом.

ПРАКТИКА 4. Что делает студент:
  1. GigaChatClient.generate() — вызов Сбер GigaChat через официальный SDK
  2. OllamaClient.generate()   — вызов локальной модели через HTTP API Ollama
  3. count_tokens()            — оценка длины промпта до отправки

Готово и трогать не нужно: build_client() и выбор бэкенда по LLM_BACKEND.

Критерии приёмки:
  - смена LLM_BACKEND с gigachat на ollama не требует правки orchestrator.py
  - длина промпта считается до отправки и логируется
  - оба клиента принимают один и тот же список messages и возвращают строку

НЕ МЕНЯТЬ: сигнатуру generate(messages, temperature) — она объявлена в contracts.py
и на неё опирается оркестратор.

Зачем абстракция. Учебные квоты кончаются, сеть в аудитории падает, а занятие
должно продолжаться. Ollama — фолбэк, который работает офлайн. Заодно это
материал для сравнения авторегрессионной модели и reasoning-модели из Л4:
у DeepSeek-R1 в ответе виден блок рассуждений, у GigaChat — нет.

Третий бэкенд — fake_llm.FakeClient, офлайн-заглушка без сети и ключей. Она
нужна для отладки, когда недоступны оба клиента, и ваши реализации не заменяет:
работа, сданная на LLM_BACKEND=fake, не принимается.
"""

import re
import requests

import config
from contracts import LLMClient

_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
 
def _estimate_tokens(text: str) -> int:
    """Грубая оценка числа токенов (~1 токен на 3 символа), всегда >= 0."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def _strip_thinking(text: str) -> str:
    """Убирает теги <think>...</think> из вывода reasoning-моделей."""
    cleaned = _THINK_TAG_RE.sub("", text or "").strip()
    return cleaned if cleaned else (text or "").strip()

class GigaChatClient:
    """Клиент Сбер GigaChat API."""

    def __init__(self):
        self.model = config.GIGACHAT_MODEL
        # TODO (П4): создать клиент
        # from gigachat import GigaChat
        # self._client = GigaChat(credentials=config.GIGACHAT_CREDENTIALS,
        #                         model=self.model,
        #                         verify_ssl_certs=config.GIGACHAT_VERIFY_SSL)

    def generate(self, messages: list[dict], temperature: float = 0.3) -> str:
        """Отправить диалог в GigaChat и вернуть текст ответа.

        SDK принимает структуру вида {"messages": [...], "temperature": ...}.
        Ответ лежит в response.choices[0].message.content.
        Не забудьте обработать сетевую ошибку: занятие не должно падать трассировкой.
        """
        raise NotImplementedError("П4: реализуйте вызов GigaChat")

    def count_tokens(self, text: str) -> int:
        """Оценка длины в токенах.

        У GigaChat есть метод tokens_count. Если он недоступен, дайте оценку:
        для русского текста примерно один токен на 3 символа. Точность здесь
        не главное — важно видеть порядок величины и связать его со стоимостью.
        """
        return _estimate_tokens(text)

class OllamaClient:
    """Клиент локального инференса через Ollama."""

    def __init__(self):
        self.model = config.OLLAMA_MODEL
        self.host = config.OLLAMA_HOST.rstrip("/")
        self.timeout = getattr(config, "OLLAMA_TIMEOUT", 120)

    def generate(self, messages: list[dict], temperature: float = 0.3) -> str:
        """POST на {host}/api/chat с телом {"model", "messages", "stream": False}.

        Ответ — в data["message"]["content"].
        У reasoning-моделей ответ приходит с блоком <think>...</think> — решите,
        показывать его пользователю или вырезать, и обоснуйте выбор на защите.
        """
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.Timeout:
            return f"Ошибка Ollama: превышено время ожидания ответа от {url}."
        except requests.ConnectionError:
            return f"Ошибка Ollama: сервис недоступен по адресу {self.host}."
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            return f"Ошибка HTTP при обращении к Ollama (статус {status})."
        except requests.RequestException as exc:
            return f"Ошибка сетевого запроса к Ollama: {exc}"
        except ValueError:
            return "Ошибка Ollama: получен некорректный JSON в ответе."

        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            return "Ошибка Ollama: в ответе отсутствует поле message.content."

        content = message.get("content") or ""
        return _strip_thinking(str(content))

    def count_tokens(self, text: str) -> int:
        """Оценка длины в токенах — та же логика, что и в GigaChatClient."""
        return _estimate_tokens(text) # Примерный подсчёт (3 символа = 1 токен)


def build_client() -> LLMClient:
    """Выбрать бэкенд по конфигурации. Готово, менять не нужно."""
    if config.LLM_BACKEND == "ollama":
        return OllamaClient()
    if config.LLM_BACKEND == "gigachat":
        return GigaChatClient()
    if config.LLM_BACKEND == "fake":
        # Импорт внутри ветки: без него fake_llm тянулся бы при любом бэкенде
        from fake_llm import FakeClient

        return FakeClient()
    raise ValueError(
        f"Неизвестный LLM_BACKEND: {config.LLM_BACKEND!r}. "
        f"Допустимо: gigachat | ollama | fake"
    )
