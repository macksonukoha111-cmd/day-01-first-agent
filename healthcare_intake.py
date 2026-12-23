import json
import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv(
        "OPENAI_BASE_URL",
        "http://localhost:11434/v1"
    )
)

MODEL = os.getenv("OPENAI_MODEL", "qwen2.5:3b")


QUESTIONS = [
    ("preferred_name", "What name should the healthcare team use?"),
    ("age_range", "What is your age range? For example: 18-30, 31-45, 46-60, or 60+"),
    ("preferred_language", "What is your preferred language for communication?"),
    ("appointment_type", "What type of appointment are you requesting?"),
    ("visit_reason", "Briefly describe the reason for requesting the appointment. Do not include highly sensitive information."),
    ("preferred_date", "What date or time would you prefer for the appointment?"),
    ("contact_method", "What is your preferred contact method: phone, email, or text?"),
    ("accessibility_needs", "Do you have any accessibility or communication needs? If not, type none.")
]


def collect_intake():
    print("\nHealthcare Patient Intake Agent")
    print("--------------------------------")
    print("This is an educational prototype.")
    print("Use fictional information only.")
    print("This agent does not diagnose or provide medical advice.\n")

    answers = {}

    for field_name, question in QUESTIONS:
        while True:
            answer = input(f"{question}\n> ").strip()

            if answer:
                answers[field_name] = answer
                print()
                break

            print("Please enter an answer, or type 'none'.\n")

    return answers


def create_summary(answers):
    intake_data = json.dumps(answers, indent=2)

    system_prompt = """
You are a healthcare administrative intake summarizer.

Your job is only to organize the information provided by the user.
Do not diagnose.
Do not recommend treatment.
Do not recommend medication.
Do not assess medical urgency.
Do not invent missing information.
Do not add facts that are not in the input.

Create a concise administrative summary with these sections:

1. Patient-provided information
2. Appointment request
3. Communication preferences
4. Accessibility needs
5. Information that is missing
6. Safety reminder

The safety reminder must say that this prototype is not medical advice
and that urgent or emergency concerns should be handled by appropriate
local healthcare or emergency services.
"""

    user_prompt = f"""
Create an administrative intake summary from this synthetic patient data:

{intake_data}
"""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    return response.choices[0].message.content


def save_intake(answers, summary):
    output = {
        "synthetic_patient_data": answers,
        "administrative_summary": summary
    }

    with open("intake_summary.json", "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)


def main():
    answers = collect_intake()

    print("\nCreating administrative summary...\n")

    try:
        summary = create_summary(answers)
        print("=" * 60)
        print(summary)
        print("=" * 60)

        save_intake(answers, summary)

        print("\nSaved to: intake_summary.json")

    except Exception as error:
        print(f"\nAn error occurred: {error}")


if __name__ == "__main__":
    main()