import os

import dotenv
from openai import OpenAI

dotenv.load_dotenv()
BASE_URL = "https://api.groq.com/openai/v1"
API_KEY = "GROQ_API_KEY"
MODEL = "openai/gpt-oss-20b"


class Analyzer:
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv(API_KEY), base_url=BASE_URL)

        """Make rules for LLM to answer"""
        self.messages = [
            {
                "role": "system",
                "content": "Classify the sentiment of the text as positive, negative, or neutral.",
            },
            {
                "role": "user",
                "content": "I absolutely loved this movie but I like the side character more",
            },
            {"role": "assistant", "content": "This sentence is: positive"},
            {
                "role": "user",
                "content": "This book is terrible, It's woke and the content is not greate",
            },
            {"role": "assistant", "content": "This sentence is: negative"},
            {
                "role": "user",
                "content": "My girlfriend is wearing a black dress with her white shoes",
            },
            {"role": "assistant", "content": "This sentence is: neutral"},
        ]

    def sentiment_analysis(self, text):
        response = self.llm.chat.completions.create(
            model=MODEL,
            temperature=0.1,
            messages=[*self.messages, {"role": "user", "content": text}],
        )

        return response.choices[0].message.content


def main():
    # Test sentences
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("I love playing badminton")
    print(sentiment)


if __name__ == "__main__":
    main()
