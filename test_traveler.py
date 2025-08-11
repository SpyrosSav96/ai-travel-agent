from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.config.config import GROQ_API_KEY

# Initialize the LLM
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.3
)

# Define the prompt
itinerary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful travel assistant. Create a day trip itinerary for {city} based on user's interests: {interests}. Provide a brief, bulleted itinerary."),
    ("user", "Create an itinerary for my day trip.")
])

# Generate itinerary function
def generate_itinerary(city: str, interests: list[str]) -> str:
    response = llm.invoke(
        itinerary_prompt.format_messages(city=city, interests=', '.join(interests))
    )
    return response.content

# -------- TEST CALL --------
if __name__ == "__main__":
    city = "Athens"
    interests = ["history", "local food", "museum visits"]

    itinerary = generate_itinerary(city, interests)
    print("\nGenerated Itinerary:\n")
    print(itinerary)
