from autogpt.ai_detector import StateOfTheArtAIDetector


def test_returns_uncertain_for_short_text():
    detector = StateOfTheArtAIDetector()

    result = detector.detect("This is too short to classify reliably.")

    assert result.label == "uncertain"
    assert result.ai_probability == 0.5
    assert result.confidence == 0.0
    assert result.signals["insufficient_content"] == 1.0


def test_detects_likely_ai_for_repetitive_uniform_text():
    detector = StateOfTheArtAIDetector()
    text = (
        "Moreover, this framework delivers reliable outcomes and efficient planning. "
        "Furthermore, this framework delivers reliable outcomes and efficient planning. "
        "In addition, this framework delivers reliable outcomes and efficient planning. "
        "Overall, this framework delivers reliable outcomes and efficient planning. "
        "Therefore, this framework delivers reliable outcomes and efficient planning. "
        "In conclusion, this framework delivers reliable outcomes and efficient planning."
    )

    result = detector.detect(text)

    assert result.label == "likely_ai"
    assert result.ai_probability >= 0.8
    assert 0 <= result.confidence <= 1


def test_marks_varied_narrative_text_as_non_ai_extreme():
    detector = StateOfTheArtAIDetector()
    text = (
        "I got to the station early because the rain started out of nowhere, and I "
        "didn't trust the bus app. A guitarist under the awning switched from jazz "
        "to old pop songs, which made two strangers laugh and sing the chorus. "
        "When the train finally arrived, everyone rushed in except one older man who "
        "waited for a woman with a stroller. We ended up talking about neighborhood "
        "cafes, missed birthdays, and why city maps never show the steepest hills."
    )

    result = detector.detect(text)

    assert result.label in {"likely_human", "uncertain"}
    assert result.ai_probability < 0.65
    assert 0 <= result.confidence <= 1
