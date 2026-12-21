from dataclasses import dataclass
from typing import ClassVar, Dict, FrozenSet, List


@dataclass(frozen=True)
class HTRVocabulary:
    """ Klasa reprezentująca słownik znaków dla systemu HTR. Zawiera listę znaków, metody do mapowania
        znaków na indeksy i odwrotnie, oraz właściwości związane z diakrytykami i interpunkcją. """
    characters: tuple[str, ...]

    _SAFE_SYMBOL_NAMES: ClassVar[Dict[str, str]] = {
        " ": "space",
        "!": "exclamation",
        '"': "quote",
        "'": "apostrophe",
        "(": "lparen",
        ")": "rparen",
        ",": "comma",
        "-": "hyphen",
        ".": "dot",
        "/": "slash",
        ":": "colon",
        ";": "semicolon",
        "?": "question",
    }

    def __post_init__(self) -> None:
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("Lista znaków w HTRVocabulary zawiera duplikaty.")

    @classmethod
    def default_polish_htr(cls) -> "HTRVocabulary":
        chars: List[str] = [
            "!", '"', "'", "(", ")", ",", "-", ".", "/",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ":", ";", "?",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
            "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
            "u", "v", "w", "x", "y", "z",
            "Ó", "ó", "Ą", "ą", "Ć", "ć", "Ę", "ę", "Ł", "ł",
            "Ń", "ń", "Ś", "ś", "Ź", "ź", "Ż", "ż",
        ]
        return cls(characters=tuple(chars))

    @property
    def num_classes(self) -> int:
        return len(self.characters) + 1

    @property
    def char_to_idx(self) -> Dict[str, int]:
        mapping: Dict[str, int] = {"[blank]": 0}
        for idx, ch in enumerate(self.characters, start=1):
            mapping[ch] = idx
        return mapping

    @property
    def idx_to_char(self) -> Dict[int, str]:
        return {idx: ch for ch, idx in self.char_to_idx.items()}

    @property
    def polish_diacritics(self) -> FrozenSet[str]:
        diacritics = frozenset("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
        return frozenset(c for c in self.characters if c in diacritics)

    @property
    def punctuation_chars(self) -> FrozenSet[str]:
        return frozenset(
            c for c in self.characters if not c.isalnum() and not c.isspace()
        )

    @property
    def writing_zones(self) -> Dict[str, FrozenSet[str]]:
        char_set = frozenset(self.characters)
        return {
            "ascender": frozenset("bdfhkltćłńóśźż") & char_set,
            "descender": frozenset("gjpqyąę") & char_set,
            "x_height": frozenset("acemnorsuvwxz") & char_set,
            "full_height": frozenset(
                c for c in self.characters if c.isupper() or c.isdigit()
            ),
        }

    def to_safe_folder_name(self, char: str) -> str:
        if char in self._SAFE_SYMBOL_NAMES:
            return self._SAFE_SYMBOL_NAMES[char]
        if char.isdigit():
            return f"digit_{char}"
        if char.isalpha():
            suffix = "upper" if char.isupper() else "lower"
            return f"{char}_{suffix}"
        return f"sym_{ord(char):04x}"