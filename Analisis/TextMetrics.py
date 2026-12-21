from collections.abc import Sequence


def _levenshtein_distance(reference: str, hypothesis: str) -> int:
    """ Oblicza dystans Levenshteina między dwoma ciągami znaków. """
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous = list(range(len(hypothesis) + 1))
    for row_number, reference_char in enumerate(reference, start=1):
        current = [row_number]
        for column_number, hypothesis_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_number] + 1,
                    previous[column_number - 1] + (reference_char != hypothesis_char),
                )
            )
        previous = current
    return previous[-1]


def calculate_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """ Oblicza Character Error Rate w procentach (0.0-100.0) jako (dystans znakowy / suma znaków) * 100. """
    if len(references) != len(hypotheses):
        raise ValueError("Liczba referencji musi być zgodna z liczbą hipotez.")

    reference_chars = sum(len(reference) for reference in references)
    hypothesis_chars = sum(len(hypothesis) for hypothesis in hypotheses)
    if reference_chars == 0:
        return 0.0 if hypothesis_chars == 0 else 100.0

    edit_distance = sum(
        _levenshtein_distance(reference, hypothesis)
        for reference, hypothesis in zip(references, hypotheses)
    )
    return (edit_distance / reference_chars) * 100.0


def calculate_word_edit_distance(reference: str, hypothesis: str) -> int:
    """ Oblicza dystans Levenshteina na poziomie słów. """
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    previous = list(range(len(hypothesis_words) + 1))
    for row_number, reference_word in enumerate(reference_words, start=1):
        current = [row_number]
        for column_number, hypothesis_word in enumerate(hypothesis_words, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_number] + 1,
                    previous[column_number - 1] + (reference_word != hypothesis_word),
                )
            )
        previous = current
    return previous[-1]


def calculate_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """ Oblicza Word Error Rate w procentach (0.0-100.0) jako (dystans słowny / liczba słów referencji) * 100. """
    if len(references) != len(hypotheses):
        raise ValueError("Liczba referencji musi być zgodna z liczbą hipotez.")

    reference_words = sum(len(reference.split()) for reference in references)
    hypothesis_words = sum(len(hypothesis.split()) for hypothesis in hypotheses)
    if reference_words == 0:
        return 0.0 if hypothesis_words == 0 else 100.0

    edit_distance = sum(
        calculate_word_edit_distance(reference, hypothesis)
        for reference, hypothesis in zip(references, hypotheses)
    )
    return (edit_distance / reference_words) * 100.0