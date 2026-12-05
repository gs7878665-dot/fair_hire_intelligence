import io
import json
import os
from dotenv import load_dotenv

load_dotenv(override=True)

from docx import Document
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from google import genai
from google.genai import types
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

app = Flask(__name__)
CORS(app)

SYSTEM_INSTRUCTION = (
    "Extract skills strictly and literally. Do NOT give credit for implied or adjacent tools "
    "(e.g., having MongoDB does not count for PostgreSQL; having Python does not count for PySpark). "
    "Evaluate each required skill independently—do not tank a candidate's alignment score solely "
    "because their past title differs from the JD title."
)

RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "required_skills_in_jd": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
            description="Every distinct technical skill, tool, language, framework, or certification explicitly required in the JD.",
        ),
        "matched_skills": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
            description="Exact items from required_skills_in_jd that are explicitly proven in the candidate's resume.",
        ),
        "missing_skills": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
            description="Exact items from required_skills_in_jd absent from the resume.",
        ),
        "experience_and_project_alignment": types.Schema(
            type=types.Type.INTEGER,
            description="Integer 0-100 strictly measuring how well the candidate's projects/experience align with the core role responsibilities.",
        ),
        "brief_rationale": types.Schema(
            type=types.Type.STRING,
            description="A sharp 2-sentence technical summary explaining the match quality and primary skill gaps.",
        ),
        "company_fit_note": types.Schema(
            type=types.Type.STRING,
            description="1-2 sentences comparing the candidate to the company reference data, or empty string if none provided.",
        ),
    },
    required=[
        "required_skills_in_jd",
        "matched_skills",
        "missing_skills",
        "experience_and_project_alignment",
        "brief_rationale",
    ],
)


def extract_text_from_file(file_storage) -> str:
    """Extract plain text from an uploaded PDF, DOCX, or TXT file."""
    filename = (file_storage.filename or "").lower()
    raw_bytes = file_storage.read()

    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if filename.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    if filename.endswith(".txt") or filename.endswith(".csv"):
        return raw_bytes.decode("utf-8", errors="replace").strip()

    raise ValueError("Unsupported file format. Please upload a PDF, DOCX, TXT, or CSV file.")


def evaluate_resume_deterministic(
    resume_text: str, job_description: str, company_context: str = ""
) -> dict:
    """Extract skills via Gemini with strict schema, then compute deterministic score in code."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment or .env file.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    company_section = ""
    if company_context:
        company_section = f"\nCOMPANY REFERENCE DATA (Past Selected Candidates):\n{company_context[:12000]}\n"

    prompt = f"""JOB DESCRIPTION:
{job_description}
{company_section}
CANDIDATE RESUME:
{resume_text}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.0,
        ),
    )

    data = json.loads(response.text)
    required_skills = data.get("required_skills_in_jd", [])
    matched_skills = data.get("matched_skills", [])
    missing_skills = data.get("missing_skills", [])
    alignment = max(0, min(100, int(data.get("experience_and_project_alignment", 0))))

    total_required = max(len(required_skills), 1)
    skill_match_ratio = (len(matched_skills) / total_required) * 100
    final_score = round((skill_match_ratio * 0.7) + (alignment * 0.3))
    status = "Selected" if final_score >= 65 else "Rejected"

    return {
        "finalScore": final_score,
        "status": status,
        "skillMatchRatio": round(skill_match_ratio),
        "experience_and_project_alignment": alignment,
        "required_skills_in_jd": required_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "brief_rationale": data.get("brief_rationale", ""),
        "company_fit_note": data.get("company_fit_note", ""),
    }


@app.route("/")
def index():
    return send_file("index.html")


@app.route("/evaluate", methods=["POST"])
def evaluate():
    try:
        if "resume" not in request.files:
            return jsonify({"error": "No resume file uploaded."}), 400

        resume_file = request.files["resume"]
        if not resume_file.filename:
            return jsonify({"error": "No resume file selected."}), 400

        job_description = (request.form.get("job_description") or "").strip()
        if not job_description:
            return jsonify({"error": "Job description is required."}), 400

        resume_text = extract_text_from_file(resume_file)
        if not resume_text:
            return jsonify({"error": "Could not extract text from the uploaded resume."}), 400

        company_context = ""
        company_filename = None
        if "company_data" in request.files and request.files["company_data"].filename:
            company_file = request.files["company_data"]
            company_filename = company_file.filename
            company_context = extract_text_from_file(company_file)

        result = evaluate_resume_deterministic(resume_text, job_description, company_context)
        result["filename"] = resume_file.filename
        result["raw_text"] = resume_text
        result["company_data_used"] = company_filename
        return jsonify(result)

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/export-pdf", methods=["POST"])
def export_pdf():
    try:
        data = request.get_json(force=True) or {}
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=40, bottomMargin=40)
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#111827"),
            spaceAfter=12,
        )
        section_style = ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "BodyTextCustom",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#374151"),
        )

        story = []
        story.append(Paragraph("Resume Screening Evaluation Report", title_style))
        story.append(Paragraph(f"<b>Candidate File:</b> {data.get('filename', 'N/A')}", body_style))
        story.append(
            Paragraph(
                f"<b>Status:</b> {data.get('status', 'N/A')} &nbsp;|&nbsp; "
                f"<b>Final Score:</b> {data.get('finalScore', 0)}/100 &nbsp;|&nbsp; "
                f"<b>Skill Coverage:</b> {data.get('skillMatchRatio', 0)}%",
                body_style,
            )
        )
        story.append(Spacer(1, 10))

        story.append(Paragraph("Technical Rationale", section_style))
        story.append(Paragraph(data.get("brief_rationale", "N/A"), body_style))

        def add_list_section(title: str, items: list):
            story.append(Paragraph(title, section_style))
            if not items:
                story.append(Paragraph("None", body_style))
                return
            for item in items:
                story.append(Paragraph(f"• {item}", body_style))

        add_list_section("Matched Skills", data.get("matched_skills", []))
        add_list_section("Missing Skills", data.get("missing_skills", []))

        doc.build(story)
        buffer.seek(0)
        return send_file(
            buffer,
            as_attachment=True,
            download_name="resume_evaluation_report.pdf",
            mimetype="application/pdf",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
