import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
import json
from pypdf import PdfReader
from docx import Document
import time

load_dotenv()

my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key missing")

client=Groq(api_key=my_api_key)

model="openai/gpt-oss-120b"
role="user"

job_description=f"""
Your responsibilities
Design, implement, and maintain Java services using Spring Boot and REST APIs. Write and maintain automated unit and integration tests.
Modernize legacy applications and migrate components to cloud‑native architectures.
Participate in code reviews, Agile ceremonies, and continuous improvement activities. Refactor code for performance, readability, and maintainability.
Contribute to CI/CD pipelines and deployment automation with GitLab CI/Jenkins.
Collaborate with cross‑functional teams and Nokia experts across multiple R&D sites.
Utilize AI‑assisted development tools (e.g., GitHub Copilot, Cursor) to boost productivity.
Document technical decisions and maintain project artifacts in Jira/Confluence. Support troubleshooting and bug fixing in Linux‑based container environments.
Your skills and experience
Must have:

Bachelor's or Master's degree in Computer Science, Software Engineering, or a related field, with up to 3 years of professional experience.
Proficiency in Java, Spring Boot, RESTful API design, and object-oriented design principles. Hands-on experience with Docker, Linux, Git, automated testing practices, and Agile/Scrum methodologies.
Familiarity with AI-assisted development tools such as GitHub Copilot or Cursor, along with good English communication skills.
 

Good to have:  

Basic knowledge of CI/CD tools such as GitLab CI or Jenkins. Familiarity with Helm for application deployment and configuration management.
Exposure to container orchestration platforms such as Kubernetes or OpenShift. Understanding of microservice architectures and experience with relational databases such as PostgreSQL, MariaDB, or Oracle.
"""

class JobDesc(BaseModel):
    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    minimum_experience: float | None
    education_requirements: list[str]
    responsibilities: list[str]

jobDSchema=JobDesc.model_json_schema()

response_format={
    "type": "json_object"
}

system_prompt=f"""
You are an expert HR assistant 
Your job is to analyse the job description and extract structed information from them
Return only valid JSON matching this schema:
{jobDSchema}

IMPORTANT:
Do NOT return the schema itself.
Do NOT create new fields.
Fill the schema with actual information extracted from the job description.

If minimum experience is not mentioned, return null.
If information for a list is missing, return an empty list.
Do not invent information.
"""

user_prompt=f"""
Analyse the following job description
{job_description}
"""

message_system={
    "role":"system",
    "content":system_prompt
}

message_user={
    "role":"user",
    "content":user_prompt
}

messages=[message_system, message_user]

response = client.chat.completions.create(model=model, messages=messages, response_format=response_format)

answer=response.choices[0].message.content

raw_json=answer

# print(raw_json)

job_data=json.loads(raw_json)

job=JobDesc(**job_data)

# print(job)


class Experience(BaseModel):
    company: str
    role: str
    duration: str
    description: str
    skills_used: list[str]

class Resume(BaseModel):
    name:str | None = None
    email:str | None = None
    phone:str | None = None
    total_experience_years: float | None = None
    skills:list[str] = Field(default_factory=list)
    experiences:list[Experience] = Field(default_factory=list)
    project:list[str] = Field(default_factory=list)
    certifications:list[str] = Field(default_factory=list)

class MatchResult(BaseModel):
    score: float
    details: dict

resume_schema=Resume.model_json_schema()

# final score 
def final_score(job,resume):
    match_schema = MatchResult.model_json_schema()
    prompt = f"""
    You are an HR recruiter.

    Compare the candidate's resume with the job description.

    JOB DESCRIPTION:
    {job.model_dump_json(indent=2)}

    CANDIDATE RESUME:
    {resume.model_dump_json(indent=2)}
    Return JSON matching this schema:

    {match_schema}

    Give me:

    1. Candidate name
    2. Matching skills
    3. Missing important skills
    4. Whether experience requirement is met
    5. Overall match percentage from 0 to 100
    6. A short final verdict

    Keep the response concise and easy to read.
    """
    message={
        "role": "user",
        "content" : prompt
    }
    messages=[message]
    response_format={
        "type": "json_object"
    }
    response = client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    data = json.loads(response.choices[0].message.content)
    return MatchResult(**data)

# parsing resume
def parse_resume(resume_text):
    system_prompt = f"""
    You are an expert resume parser.

    Extract information from the resume based on its meaning,
    not only based on exact section headings.

    Different resumes may use different headings.

    For example:
    - Experience
    - Professional Experience
    - Work History
    - Employment
    - Internships

    These may all contain relevant experience.

    Skills may also appear in the skills section, work experience,
    internships or projects.

    Return ONLY valid JSON matching this schema:

    {resume_schema}

    Important rules:

    1. Do not invent information.
    2. If a value is not available, return null.
    3. If a list has no information, return an empty list.
    4. Include internships inside experiences.
    5. Extract skills mentioned across the entire resume.
    """
    user_prompt = f"""
    Parse the following resume:
    {resume_text}
    """
    message_system={
        "role" : "system",
        "content" : system_prompt
    }
    message_user={
        "role" : "user",
        "content" : user_prompt
    }
    messages=[message_system, message_user]
    response_format={
        "type": "json_object"
    }
    response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    raw_output=response.choices[0].message.content
    data=json.loads(raw_output)
    resume=Resume(**data)
    return resume

# reading resume in pdf or docx
def read_pdf(file_path):
    reader=PdfReader(file_path)
    text=""
    for page in reader.pages:
        page_text=page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def read_docx(file_path):
    document=Document(file_path)
    text=""
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text+=cell.text + "\n"
    return text

def read_resume(file_path):
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    else:
        return None

resume_folder=Path("resume")
all_results=[]

for file_path in resume_folder.iterdir():
    if file_path.suffix.lower() not in [".pdf", ".docx"]:
        continue
    print("\nProcessing: ", file_path.name)
    resume_text=read_resume(file_path)
    parsed_resume=parse_resume(resume_text)
    time.sleep(5)
    result=final_score(job, parsed_resume)

    time.sleep(5)
    print("Score:", result.score)
    all_results.append({
        "name": parsed_resume.name,
        "score": result.score,
        "details": result.details
    })
all_results.sort(
    key=lambda candidate: candidate["score"],
    reverse=True
)
top_2 = all_results[:2]
worst_2 = all_results[-2:]


print("TOP 2 CANDIDATES")
for candidate in top_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])

print("LOWEST 2 CANDIDATES")
for candidate in worst_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )
    print(candidate["details"])