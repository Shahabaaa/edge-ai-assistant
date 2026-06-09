from __future__ import annotations


class SpeechInput:
    def listen(self) -> str:
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise RuntimeError("Install speech support with `pip install -e .[speech]`.") from exc

        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            audio = recognizer.listen(source)
        return recognizer.recognize_google(audio)


class SpeechOutput:
    def __init__(self) -> None:
        try:
            import pyttsx3
        except ImportError as exc:
            raise RuntimeError("Install speech support with `pip install -e .[speech]`.") from exc
        self.engine = pyttsx3.init()

    def say(self, text: str) -> None:
        self.engine.say(text)
        self.engine.runAndWait()
