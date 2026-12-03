"""Write questionnaire.json: an OP consultation form for trying Scribe.

It covers what Filly can fill: free text, numbers, yes/no, single and
multiple choice, dates, a value-set choice, and the structured types
(symptoms, allergies, current medications, diagnosis, prescription,
investigations). Question ids are stable, so re-running gives the same file.

    python3 build_questionnaire.py
"""

import json
import uuid
from pathlib import Path

NAMESPACE = uuid.UUID("6f1d3c52-6a8e-4c1b-9a51-0c2d8f6e4b10")


def question(link_id, text, qtype, **extra):
    return {
        "id": str(uuid.uuid5(NAMESPACE, link_id)),
        "link_id": link_id,
        "text": text,
        "type": qtype,
        **extra,
    }


def choice(link_id, text, options, **extra):
    return question(
        link_id,
        text,
        "choice",
        answer_option=[{"value": option} for option in options],
        **extra,
    )


def structured(link_id, text, structured_type, **extra):
    return question(
        link_id, text, "structured", structured_type=structured_type, **extra
    )


def group(link_id, text, questions):
    return question(link_id, text, "group", questions=questions)


QUESTIONS = [
    group(
        "complaint",
        "Presenting complaint",
        [
            question(
                "chief_complaint",
                "Chief complaint",
                "text",
                description="The main reason for the visit, in brief.",
            ),
            question(
                "hpi",
                "History of present illness",
                "text",
                description="How the illness started and progressed.",
            ),
            question("onset_date", "Date of onset", "date"),
            structured("symptoms", "Symptoms", "symptom"),
            question("fever", "Fever", "boolean"),
            choice(
                "associated_symptoms",
                "Associated symptoms",
                [
                    "Headache",
                    "Body ache",
                    "Chills",
                    "Cough",
                    "Sore throat",
                    "Runny nose",
                    "Nausea",
                    "Vomiting",
                    "Loss of appetite",
                    "Burning urination",
                ],
                repeats=True,
            ),
            choice("pain_severity", "Pain severity", ["Mild", "Moderate", "Severe"]),
            question("pain_score", "Pain score (0-10)", "integer"),
            question(
                "pain_site",
                "Site of pain",
                "choice",
                answer_value_set={"slug": "system-body-site"},
            ),
        ],
    ),
    group(
        "history",
        "History",
        [
            question("past_history", "Past medical and surgical history", "text"),
            structured("current_medications", "Current medications", "medication_statement"),
            structured("allergies", "Allergies", "allergy_intolerance"),
            choice(
                "smoking",
                "Smoking status",
                ["Never smoked", "Former smoker", "Current smoker"],
            ),
            choice("alcohol", "Alcohol use", ["None", "Occasional", "Regular"]),
            question("family_history", "Family history", "text"),
        ],
    ),
    group(
        "vitals",
        "Vitals",
        [
            question("temperature", "Temperature (°F)", "decimal"),
            question("pulse", "Pulse rate (beats/min)", "integer"),
            question("systolic", "Systolic blood pressure (mmHg)", "integer"),
            question("diastolic", "Diastolic blood pressure (mmHg)", "integer"),
            question("spo2", "SpO2 (%)", "integer"),
            question("respiratory_rate", "Respiratory rate (breaths/min)", "integer"),
            question("weight", "Weight (kg)", "decimal"),
        ],
    ),
    group(
        "examination",
        "Examination and assessment",
        [
            question("general_exam", "General examination", "text"),
            question("systemic_exam", "Systemic examination", "text"),
            structured("diagnosis", "Diagnosis", "diagnosis"),
        ],
    ),
    group(
        "plan",
        "Plan",
        [
            structured("prescription", "Prescription", "medication_request"),
            structured("investigations", "Investigations", "service_request"),
            question("other_investigation", "Other Investigation", "text"),
            question("advice", "Advice to patient", "text"),
            question("follow_up", "Follow-up date", "date"),
        ],
    ),
]

QUESTIONNAIRE = {
    "title": "OP Consultation",
    "slug": "op-consultation",
    "description": "General outpatient consultation: complaint, history, "
    "medications, vitals, examination, diagnosis and plan.",
    "status": "active",
    "subject_type": "encounter",
    "version": "1.0",
    "questions": QUESTIONS,
}

if __name__ == "__main__":
    path = Path(__file__).with_name("questionnaire.json")
    path.write_text(json.dumps(QUESTIONNAIRE, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {path}")
