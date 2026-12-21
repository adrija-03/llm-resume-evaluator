import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
import json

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

print(job)
