"""Маскування персональних даних перед відправкою моделі.

Детерміновано, без моделей: ПІБ, РНОКПП, дати народження, номери карток, IBAN, телефони,
email, паспорти й адреси замінюються стабільними псевдонімами ([PERSON_1], [RNOKPP_2], ...).
Таблиця відповідності живе тільки локально, у Vault одного розбору: модель бачить лише
псевдоніми, інструменти отримують справжні значення (unmask аргументів), а фінальний звіт
для аналітика розмасковується.

Джерела виявлення:
1. словник відомих значень зі сховища банку (ПІБ клієнтів-фізосіб, директорів, контрагентів-осіб,
   санкційного переліку; РНОКПП, дати народження, номери карток) — точний збіг у будь-якому порядку слів;
2. регулярні вирази для ідентифікаторів у вільному тексті (призначення платежу, нотатки, документи);
3. евристика для ПІБ, яких немає у сховищі: 2–3 слова з великої літери, одне з яких — відоме ім'я.

Ідентифікатори системи (C1001, T000123, K5075, ATM-358, chunk_id) не маскуються: на них
спирається детермінована перевірка посилань (verify).
"""
from __future__ import annotations

import contextvars
import json
import re
from collections import defaultdict
from typing import Any

KINDS = ("PERSON", "RNOKPP", "DOB", "CARD", "IBAN", "PHONE", "EMAIL", "PASSPORT", "ADDRESS")
TOKEN_RE = re.compile(r"\[(?:" + "|".join(KINDS) + r")_\d+\]")

_APOS = str.maketrans({"’": "'", "ʼ": "'", "`": "'"})
_W = r"[A-Za-zА-Яа-яІіЇїЄєҐґЁёЪъЫыЭэ'’ʼ\-]"  # символ слова для меж імен
_CAP = r"[А-ЯІЇЄҐЁЪЫЭ][а-яіїєґёъыэ'’ʼ]+(?:-[А-ЯІЇЄҐ][а-яіїєґ'’ʼ]+)?"

# Поширені українські й російські імена (для евристики ПІБ поза сховищем).
FIRST_NAMES = """
Олександр Андрій Дмитро Сергій Максим Іван Богдан Тарас Віталій Роман Павло Юрій Остап Назар Денис Олег Микола Василь
Володимир Петро Михайло Ігор Віктор Анатолій Григорій Євген Артем Ярослав Степан Федір Кирило Антон Ілля Борис Валерій
Олена Ірина Наталія Оксана Марія Юлія Тетяна Анна Катерина Софія Дарина Вікторія Людмила Галина Світлана Ольга Надія
Валентина Лариса Христина Мирослава Яна Інна Алла Зоя Віра Любов Поліна Аліна Діана Кристина Уляна Леся Роксолана
Александр Андрей Дмитрий Сергей Иван Виталий Павел Юрий Николай Василий Владимир Михаил Игорь Евгений Алексей Константин
Елена Ирина Наталья Оксана Мария Юлия Татьяна Екатерина Дарья Виктория Людмила Светлана Ольга Надежда Анастасия
""".split()
_STEMS = {n.lower()[:-1] if len(n) > 4 else n.lower() for n in FIRST_NAMES}

# Слова з великої літери, які не є частиною ПІБ навіть поруч з іменем.
_NOT_NAME = {"тов", "фоп", "пат", "прат", "банк", "банка", "закон", "положення", "додаток", "відділення", "україни", "україна",
             "київ", "львів", "дніпро", "харків", "одеса", "оплата", "переказ", "повернення", "договір", "зарплата"}

REGEXES: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[0-9A-Z]){11,30}\b")),
    ("CARD", re.compile(r"(?<![\d*])\d{4}[ -]?[*xXхХ•]{2,8}(?:[ -]?[*xXхХ•]{2,4})?[ -]?\d{4}(?![\d*])")),
    ("CARD", re.compile(r"(?<!\d)\d{4}(?:[ -]?\d{4}){2}[ -]?\d{4,7}(?!\d)")),
    ("PHONE", re.compile(r"(?<![\w+])(?:\+?380[ -]?\(?\d{2}\)?|(?:\+?38[ -]?)?\(?0\d{2}\)?)[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)")),
    ("RNOKPP", re.compile(r"(?<![\w.,])\d{10}(?!\d)(?![.,]\d)")),
    ("PASSPORT", re.compile(r"(?<!\w)[А-ЯІЇЄҐ]{2}[ №]?\d{6}(?!\d)")),
    # контекстні шаблони: маскується лише група v, слово-підказка лишається
    ("PASSPORT", re.compile(r"(?i)(?:паспорт|id-картк|id card|passport)[\w\s:№#-]{0,12}?(?<!\d)(?P<v>\d{9})(?!\d)")),
    ("DOB", re.compile(r"(?i)(?:народження|народився|народилася|рождения|born|д\.\s?н\.|р\.\s?н\.|dob)[\s:,-]{0,3}(?P<v>\d{2}[./]\d{2}[./](?:19|20)\d{2}|(?:19|20)\d{2}-\d{2}-\d{2})")),
    ("DOB", re.compile(r"\b\d{2}\.\d{2}\.(?:19|20)\d{2}(?=\s*(?:р\.\s?н\.|г\.\s?р\.|року народження))")),
    ("ADDRESS", re.compile(r"(?i)(?<!\w)(?:вул\.|вулиця|ул\.|улица|просп\.|проспект|бульв\.|бульвар|пров\.|провулок|пл\.|площа|street|st\.|avenue|ave\.)\s*"
                           r"[^\n,;\"]{2,40}?,?\s*(?:буд\.|б\.|д\.|дом|house|№)?\s*\d+[а-яa-z]?(?:\s*,?\s*(?:кв\.|квартира|apt\.?|оф\.)\s*\d+)?")),
]


def _norm_name(s: str) -> tuple:
    return tuple(sorted(s.lower().translate(_APOS).split()))


def _digits(s: str) -> str:
    return re.sub(r"[\s-]", "", s)


# ---------------------------------------------------------------- що вважаємо ПД у сховищі
def pii_inventory(bank) -> dict[str, set[str]]:
    """Усі персональні дані зі структурованих полів сховища — для словника маскування і для перевірки витоків."""
    inv: dict[str, set[str]] = defaultdict(set)
    for c in bank.clients.values():
        if c.get("type") in ("individual", "fop") and c.get("name"):
            inv["PERSON"].add(c["name"])
        if c.get("director"):
            inv["PERSON"].add(c["director"])
    for cp in bank.counterparties.values():
        name = cp.get("name") or ""
        if cp.get("kind") == "person" and name:
            inv["PERSON"].add(re.sub(r"\s*\(.*?\)\s*$", "", name).strip())
        if cp.get("rnokpp"):
            inv["RNOKPP"].add(cp["rnokpp"])
        if cp.get("birth_date"):
            inv["DOB"].add(cp["birth_date"])
        for m in REGEXES[2][1].finditer(name):
            inv["CARD"].add(m.group(0))
    for w in bank.watchlist:
        inv["PERSON"].add(w["name"])
        if w.get("rnokpp"):
            inv["RNOKPP"].add(w["rnokpp"])
        if w.get("birth_date"):
            inv["DOB"].add(w["birth_date"])
    for e in bank.atm_events:
        if e.get("card"):
            inv["CARD"].add(e["card"])
    return dict(inv)


def _known_regex(inv: dict[str, set[str]]) -> re.Pattern | None:
    alts = []
    for name in inv.get("PERSON", ()):
        parts = [re.escape(p) for p in name.translate(_APOS).replace("'", "\u0001").split()]
        if len(parts) < 2:
            continue
        for order in (parts, parts[::-1]):
            alts.append(r"\s+".join(order).replace("\u0001", "['’ʼ`]"))
    for kind in ("RNOKPP", "DOB", "CARD"):
        alts += [re.escape(v) for v in inv.get(kind, ())]
    if not alts:
        return None
    alts.sort(key=len, reverse=True)
    return re.compile(rf"(?<!{_W})(?:{'|'.join(alts)})(?!{_W})", re.IGNORECASE)


_HEUR = re.compile(rf"(?<!{_W}){_CAP}(?:\s+{_CAP}){{1,2}}(?!{_W})")


class Vault:
    """Таблиця псевдонімів одного розбору. Однакове значення → той самий псевдонім у всіх вузлах."""

    def __init__(self, bank=None, inventory: dict[str, set[str]] | None = None):
        inv = inventory if inventory is not None else (pii_inventory(bank) if bank is not None else {})
        self._kind_of: dict[str, str] = {}
        for k, vals in inv.items():
            for v in vals:
                self._kind_of[self._key_raw(k, v)] = k
        cache = getattr(bank, "_pii_regex", None) if bank is not None and inventory is None else None
        if cache is None:
            cache = _known_regex(inv)
            if bank is not None and inventory is None:
                try:
                    bank._pii_regex = cache
                except AttributeError:
                    pass
        self._known = cache
        self.fwd: dict[tuple, str] = {}
        self.rev: dict[str, str] = {}
        self.counts: dict[str, int] = defaultdict(int)
        self._cache: dict[str, str] = {}  # історія розмови маскується на кожному виклику — повтори з кешу

    # ----- службове
    @staticmethod
    def _key_raw(kind: str, v: str) -> tuple:
        if kind == "PERSON":
            return (kind, _norm_name(v))
        if kind in ("RNOKPP", "CARD", "PHONE", "IBAN", "PASSPORT"):
            return (kind, _digits(v).upper())
        return (kind, v.strip().lower())

    def _token(self, kind: str, surface: str) -> str:
        key = self._key_raw(kind, surface)
        tok = self.fwd.get(key)
        if tok is None:
            self.counts[kind] += 1
            tok = f"[{kind}_{self.counts[kind]}]"
            self.fwd[key] = tok
            self.rev[tok] = surface
        return tok

    def _known_kind(self, surface: str) -> str:
        if re.search(r"[A-Za-zА-Яа-яІіЇїЄєҐґ]", surface):
            return "PERSON"
        for k in ("RNOKPP", "DOB", "CARD"):
            if self._key_raw(k, surface) in self._kind_of:
                return k
        return "RNOKPP" if surface.isdigit() else "DOB" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", surface) else "CARD"

    def _heuristic(self, m: re.Match) -> str:
        words = m.group(0).split()
        if any(w.lower() in _NOT_NAME for w in words):
            return m.group(0)
        if any(any(w.lower().translate(_APOS).startswith(s) for s in _STEMS) for w in words):
            return self._token("PERSON", m.group(0))
        return m.group(0)

    def _replace(self, kind: str, m: re.Match) -> str:
        if "v" not in m.re.groupindex:
            return self._token(kind, m.group(0))
        a, b = m.span("v")
        s0 = m.start()
        return m.group(0)[: a - s0] + self._token(kind, m.group("v")) + m.group(0)[b - s0:]

    # ----- публічне
    def mask(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return text
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        out = self._mask(text)
        self._cache[text] = out
        return out

    def _mask(self, text: str) -> str:
        if self._known is not None:
            text = self._known.sub(lambda m: self._token(self._known_kind(m.group(0)), m.group(0)), text)
        for kind, rx in REGEXES:
            text = rx.sub(lambda m, k=kind: self._replace(k, m), text)
        return _HEUR.sub(self._heuristic, text)

    def unmask(self, text: str) -> str:
        if not text or not isinstance(text, str) or "[" not in text:
            return text
        return TOKEN_RE.sub(lambda m: self.rev.get(m.group(0), m.group(0)), text)

    def mask_obj(self, obj: Any) -> Any:
        """Рекурсивно маскує рядки в dict/list/tuple; інші об'єкти (блоки відповіді SDK) не чіпає."""
        if isinstance(obj, str):
            return self.mask(obj)
        if isinstance(obj, dict):
            return {k: (v if k in _ID_KEYS else self.mask_obj(v)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.mask_obj(v) for v in obj)
        return obj

    def unmask_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.unmask(obj)
        if isinstance(obj, dict):
            return {k: self.unmask_obj(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.unmask_obj(v) for v in obj)
        return obj

    def mask_messages(self, messages: list) -> list:
        """Історія у форматі Messages API: маскуються текст і результати інструментів.

        Репліки моделі (блоки SDK) лишаються як є: модель уже працює в просторі псевдонімів,
        а підписані блоки міняти не можна.
        """
        return [{**m, "content": self.mask_obj(m["content"])} if m.get("role") == "user" else m for m in messages]

    def stats(self) -> dict[str, int]:
        return dict(self.counts)

    # ----- збереження в контрольній точці графа (State.pii_vault): лише прості типи
    def dump(self) -> dict:
        return {"fwd": [[k[0], list(k[1]) if isinstance(k[1], tuple) else k[1], tok] for k, tok in self.fwd.items()],
                "rev": dict(self.rev), "counts": dict(self.counts)}

    @classmethod
    def load(cls, bank, data: dict | None) -> "Vault":
        """Таблиця з контрольної точки: після відновлення в новому процесі ті самі значення → ті самі псевдоніми."""
        v = cls(bank)
        if data:
            v.fwd = {(kind, tuple(key) if isinstance(key, list) else key): tok for kind, key, tok in data.get("fwd", [])}
            v.rev = dict(data.get("rev", {}))
            v.counts = defaultdict(int, data.get("counts", {}))
        return v


# Службові поля блоків, які не можна змінювати: ідентифікатори викликів, типи, назви інструментів.
_ID_KEYS = {"type", "role", "id", "tool_use_id", "name", "signature", "cache_control", "is_error"}

# Активна таблиця поточного розбору (contextvar: паралельні розбори в різних потоках не змішуються).
_active: contextvars.ContextVar[Vault | None] = contextvars.ContextVar("finmon_privacy_vault", default=None)


def current() -> Vault | None:
    return _active.get()


def activate(vault: Vault | None):
    return _active.set(vault)


def deactivate(token) -> None:
    _active.reset(token)


# ---------------------------------------------------------------- перевірка витоків
_TOK_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґЁё'’ʼ`]+")


class LeakScanner:
    """Шукає сирі ПД зі сховища в серіалізованому запиті до моделі. Лінійно: пари слів і числові групи."""

    def __init__(self, inventory: dict[str, set[str]]):
        self.names = {_norm_name(n): n for n in inventory.get("PERSON", ()) if len(n.split()) >= 2}
        self.max_words = max((len(k) for k in self.names), default=2)
        self.digits = {_digits(v): k for k in ("RNOKPP", "CARD") for v in inventory.get(k, ())}
        self.dobs = {v for v in inventory.get("DOB", ())}

    def scan(self, text: str) -> list[dict]:
        found = []
        words = [w.lower().translate(_APOS) for w in _TOK_RE.findall(text)]
        for n in range(2, self.max_words + 1):
            for i in range(len(words) - n + 1):
                key = tuple(sorted(words[i:i + n]))
                if key in self.names:
                    found.append({"kind": "PERSON", "value": self.names[key]})
        for m in re.finditer(r"\d[\d *-]{6,24}\d", text):
            d = _digits(m.group(0))
            for v, kind in self.digits.items():
                if v in d:
                    found.append({"kind": kind, "value": v})
        for v in self.dobs:
            if v in text:
                found.append({"kind": "DOB", "value": v})
        return found


def payload_text(payload: Any) -> str:
    """Запит до провайдера → рядок для перевірки (блоки SDK і типи Gemini через model_dump)."""
    def default(o):
        if hasattr(o, "model_dump"):
            try:
                return o.model_dump(mode="json", exclude_none=True)
            except Exception:
                return str(o)
        if isinstance(o, (bytes, bytearray)):
            return ""
        if hasattr(o, "__dict__"):
            return {k: v for k, v in vars(o).items() if not k.startswith("_")}
        return str(o)
    return json.dumps(payload, ensure_ascii=False, default=default)
