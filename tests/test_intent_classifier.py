"""
Unit tests for intent classifiers.
"""
from src.config import IntentType
from src.intent_classifier import (
    SemanticIntentClassifier,
    SimpleTFIDFClassifier,
    TrivialBaselineClassifier,
)


def test_trivial_baseline_classifier():
    clf = TrivialBaselineClassifier(majority_intent=IntentType.TECHNICAL_APP_CRASH)
    intent, conf = clf.predict("Any arbitrary query text")
    assert intent == IntentType.TECHNICAL_APP_CRASH
    assert conf == 0.50


def test_simple_tfidf_classifier():
    clf = SimpleTFIDFClassifier()
    clf.load()
    intent, conf = clf.predict("I was charged $9.99 for my subscription")
    assert intent == IntentType.BILLING_AND_SUBSCRIPTION
    assert conf > 0.0


def test_semantic_classifier_predictions():
    clf = SemanticIntentClassifier()
    clf.load()
    intent, conf = clf.predict("Why is Bluetooth disconnecting from my car speaker?")
    assert intent == IntentType.DEVICE_CONNECTIVITY
    assert 0.0 <= conf <= 1.0
