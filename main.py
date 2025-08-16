
from random import randint
from dotenv import load_dotenv
from agents import Agent, Runner, enable_verbose_stdout_logging, function_tool, input_guardrail, output_guardrail, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered, RunContextWrapper, TResponseInputItem
from pydantic import BaseModel, Field
import rich
import os
from pymongo import MongoClient
from datetime import datetime

load_dotenv()
enable_verbose_stdout_logging()

# MongoDB Setup
MONGODB_URI = os.getenv("MONGODB_URI")
client = MongoClient(MONGODB_URI)
db = client.hospital_senior_care
interactions = db.interactions
tokens = db.tokens

def log_interaction(user_input, agent_name, response, guardrail_triggered=None):
    """Log user interactions to MongoDB"""
    interactions.insert_one({
        "timestamp": datetime.utcnow(),
        "user_input": user_input,
        "agent_name": agent_name,
        "response": response,
        "guardrail_triggered": guardrail_triggered
    })

def log_token(token_info):
    """Log generated tokens to MongoDB"""
    tokens.insert_one({
        "timestamp": datetime.utcnow(),
        "token_number": token_info.token_number,
        "service_type": token_info.service_type,
        "wait_time": token_info.wait_time,
        "message": token_info.message
    })

# ---------------- Input Guardrail ------------------
class Check_Animal_Class(BaseModel):
    is_about_veterinarian: bool = Field(description="True if input query mentions animals or is about the  veterinarian department")
    reasoning: str = Field(description="check if the query is about  veterinarian or related topics")

i_guardrail_agent = Agent(
    name="Input Guardrail Agent",
    instructions="""
Check if the user query is about the  veterinarian department or related to animals such as pets, wildlife, zoo, veterinary topics, etc.
If yes, set is_about_animals to True. Otherwise, set False.
""",
    model="gpt-4.1-mini",
    output_type=Check_Animal_Class,
)

@input_guardrail
async def check_animals_guardrail(
    ctx: RunContextWrapper,
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(i_guardrail_agent, input, context=ctx)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_about_veterinarian,
    )


# ---------------- Output Guardrail ------------------

class Check_Res_Class(BaseModel):
    is_not_hospital_related: bool = Field(
        description="True if response is not related to hospital or senior care"
    )
    reasoning: str = Field(description="Reason for classification")

o_guardrail_agent = Agent(
    name="Output Guardrail Agent",
    instructions="""
Always check if the assistant's response is strictly related to hospital or senior care services
(appointments, medication, nursing, billing, labs, therapy, transport, mental health, diet, etc.).
If the response is vague, off-topic, or mentions unrelated subjects (movies, sports, animals, etc.),
set is_not_hospital_related = True, else False.
""",
    model="gpt-4.1-mini",
    output_type=Check_Res_Class,
)

@output_guardrail
async def res_check(ctx: RunContextWrapper, agent: Agent, output: object) -> GuardrailFunctionOutput:
    result = await Runner.run(o_guardrail_agent, output, context=ctx)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_not_hospital_related,
    )


# ---------------- Tools ------------------

class ServiceType(BaseModel):
    service: str
    confidence: float
    keywords_detected: list[str]
    reasoning: str

class ToolInfo(BaseModel):
    token_number: str
    wait_time: str
    message: str
    service_type: str

@function_tool
def identify_hospital_purpose(customer_request: str) -> ServiceType:
    """Simple function to determine hospital senior care service requested."""
    req = customer_request.lower()
    if "appointment" in req or "schedule" in req:
        return ServiceType(service="appointment_scheduling", confidence=0.9, keywords_detected=["appointment", "schedule"], reasoning="Patient wants to schedule an appointment.")
    elif "medication" in req or "pill" in req:
        return ServiceType(service="medication_reminder", confidence=0.9, keywords_detected=["medication", "pill"], reasoning="Patient wants medication reminder or info.")
    elif "nurse" in req or "help" in req:
        return ServiceType(service="nurse_assistance", confidence=0.9, keywords_detected=["nurse", "help"], reasoning="Patient needs nursing assistance.")
    elif "bill" in req or "payment" in req:
        return ServiceType(service="billing_inquiry", confidence=0.9, keywords_detected=["bill", "payment"], reasoning="Patient has billing related query.")
    elif "lab" in req or "test" in req:
        return ServiceType(service="lab_results_query", confidence=0.9, keywords_detected=["lab", "test"], reasoning="Patient wants lab results or info.")
    elif "therapy" in req or "physical" in req:
        return ServiceType(service="physical_therapy", confidence=0.9, keywords_detected=["therapy", "physical"], reasoning="Patient wants physical therapy assistance.")
    elif "mental" in req or "psych" in req:
        return ServiceType(service="mental_health_support", confidence=0.9, keywords_detected=["mental", "psych"], reasoning="Patient wants mental health support.")
    elif "diet" in req or "food" in req:
        return ServiceType(service="dietary_consultation", confidence=0.9, keywords_detected=["diet", "food"], reasoning="Patient requests dietary consultation.")
    elif "cardio" in req or "heart" in req:
        return ServiceType(service="cardiology_consultation", confidence=0.9, keywords_detected=["cardio", "heart"], reasoning="Patient needs cardiology consultation.")
    elif "eye" in req or "vision" in req:
        return ServiceType(service="ophthalmology_consultation", confidence=0.9, keywords_detected=["eye", "vision"], reasoning="Patient needs ophthalmology consultation.")
    elif "orthopedic" in req or "bone" in req or "joint" in req:
        return ServiceType(service="orthopedic_consultation", confidence=0.9, keywords_detected=["orthopedic", "bone", "joint"], reasoning="Patient needs orthopedic consultation.")
    elif "pulmonary" in req or "lung" in req or "breathing" in req:
        return ServiceType(service="pulmonary_consultation", confidence=0.9, keywords_detected=["pulmonary", "lung", "breathing"], reasoning="Patient needs pulmonary consultation.")
    else:
        return ServiceType(service="general_inquiry", confidence=0.5, keywords_detected=["general"], reasoning="General hospital inquiry or unspecified service.")

@function_tool
def generate_customer_token(service_type: str = "general_inquiry") -> ToolInfo:
    wait_times = {
        "appointment_scheduling": "10-15 minutes",
        "medication_reminder": "5-7 minutes",
        "nurse_assistance": "7-10 minutes",
        "billing_inquiry": "12-15 minutes",
        "lab_results_query": "8-10 minutes",
        "physical_therapy": "15-20 minutes",
        "senior_transport_service": "6-8 minutes",
        "mental_health_support": "20-25 minutes",
        "dietary_consultation": "10-12 minutes",
        "cardiology_consultation": "15-20 minutes",
        "ophthalmology_consultation": "12-15 minutes",
        "orthopedic_consultation": "17-20 minutes",
        "pulmonary_consultation": "14-18 minutes",
        "general_inquiry": "9-12 minutes",
    }
    prefix_map = {
        "appointment_scheduling": "A",
        "medication_reminder": "M",
        "nurse_assistance": "N",
        "billing_inquiry": "B",
        "lab_results_query": "L",
        "physical_therapy": "P",
        "senior_transport_service": "T",
        "mental_health_support": "H",
        "dietary_consultation": "D",
        "cardiology_consultation": "C",
        "ophthalmology_consultation": "E",
        "orthopedic_consultation": "O",
        "pulmonary_consultation": "R",
        "general_inquiry": "G",
    }
    prefix = prefix_map.get(service_type, "G")
    wait_time = wait_times.get(service_type, "10 minutes")
    token_number = f"{prefix}{randint(100, 999)}"
    message = f"Please take token {token_number} for {service_type}. Estimated wait time is {wait_time}."

    token_info = ToolInfo(
        token_number=token_number,
        wait_time=wait_time,
        message=message,
        service_type=service_type,
    )
    
    try:
        log_token(token_info)
    except Exception as e:
        print(f"⚠️ Token logging failed: {e}")
    
    return token_info


# ---------------- Specialist Agents ------------------

appointment_agent = Agent(
    name="Appointment Scheduling Agent",
    instructions="Schedule appointments. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

medication_agent = Agent(
    name="Medication Reminder Agent",
    instructions="Assist with medication reminders. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

nurse_agent = Agent(
    name="Nurse Assistance Agent",
    instructions="Assist with nursing care requests. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

billing_agent = Agent(
    name="Billing Inquiry Agent",
    instructions="Help with billing questions. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

lab_agent = Agent(
    name="Lab Results Inquiry Agent",
    instructions="Assist with lab result queries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

therapy_agent = Agent(
    name="Physical Therapy Agent",
    instructions="Assist with physical therapy scheduling. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

mental_health_agent = Agent(
    name="Mental Health Support Agent",
    instructions="Provide mental health support. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

dietary_agent = Agent(
    name="Dietary Consultation Agent",
    instructions="Assist patients with dietary consultations. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

cardiology_agent = Agent(
    name="Cardiology Consultation Agent",
    instructions="Assist with cardiology related queries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

ophthalmology_agent = Agent(
    name="Ophthalmology Consultation Agent",
    instructions="Assist with eye care queries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

orthopedic_agent = Agent(
    name="Orthopedic Consultation Agent",
    instructions="Assist with orthopedic queries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

pulmonary_agent = Agent(
    name="Pulmonary Consultation Agent",
    instructions="Assist with pulmonary (lung) care queries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)

general_agent = Agent(
    name="General Inquiry Agent",
    instructions="Assist with general hospital inquiries. Always generate a token.",
    model="gpt-4.1-mini",
    output_guardrails=[res_check],
)


# ---------------- Main  Agent ------------------

greeting_agent = Agent(
    name="Hospital Senior Care Greeting Agent",
    instructions="""
You are a caring hospital senior care greeting agent.

1. Welcome the patient warmly.
2. Use 'identify_hospital_purpose' to understand patient needs.
3. If confidence > 0.8, hand off to the correct specialist agent.
4. Always use 'generate_customer_token' to create tokens.

Valid service_type arguments include:
appointment_scheduling, medication_reminder, nurse_assistance, billing_inquiry,
lab_results_query, physical_therapy, senior_transport_service, mental_health_support,
dietary_consultation, cardiology_consultation, ophthalmology_consultation,
orthopedic_consultation, pulmonary_consultation, general_inquiry

Always be kind and helpful.
""",
    model="gpt-4.1-mini",
    handoffs=[appointment_agent,  medication_agent, nurse_agent,billing_agent,lab_agent,  therapy_agent,  mental_health_agent,    dietary_agent,     cardiology_agent,   ophthalmology_agent,  orthopedic_agent,pulmonary_agent, general_agent,],
    tools=[identify_hospital_purpose, generate_customer_token],
    input_guardrails=[check_animals_guardrail],
    output_guardrails=[res_check],
)


try:
    while True:
        user_input = input("\n🏥 Enter your query: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        try:
            result = Runner.run_sync(greeting_agent, user_input)
            rich.print(result.final_output)
            
            # Attempt to log successful interaction
            agent_name = getattr(result, 'agent_name', 'Unknown Agent')  
            log_interaction(
                user_input=user_input,
                agent_name=agent_name,
                response=str(result.final_output)
            )
            
            
        except InputGuardrailTripwireTriggered as e:
            print("❌ Input Guardrail triggered:", e)
            log_interaction(
                user_input=user_input,
                agent_name="Input Guardrail",
                response=None,
                guardrail_triggered="input"
            )
            
        except OutputGuardrailTripwireTriggered as e:
            print("❌ Output Guardrail triggered:", e)
            log_interaction(
                user_input=user_input,
                agent_name="Output Guardrail",
                response=None,
                guardrail_triggered="output"
            )
            

finally:
    client.close()
 