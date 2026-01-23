import os

from dotenv import load_dotenv
from google import genai
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def main():
    information = """
    Sir Demis Hassabis (born 27 July 1976)[6] is a British artificial intelligence (AI) researcher and entrepreneur. He is the chief executive officer and co-founder of Google DeepMind[7] and Isomorphic Labs,[8][9][10] and a UK Government AI Adviser.[11] In 2024, Hassabis and John M. Jumper were jointly awarded the Nobel Prize in Chemistry for their AI research contributions for protein structure prediction.[12][13][14]

    Hassabis is a Fellow of the Royal Society and has won awards for his research efforts, including the Breakthrough Prize, the Canada Gairdner International Award and the Lasker Award. He was appointed a CBE in 2017, and knighted in 2024 for his work on AI.[15] He was also listed among the Time 100 most influential people in the world in 2017 and 2025, and was one of the "Architects of AI" collectively chosen as Time's 2025 Person of the Year.

    Early life and education
    Hassabis was born to Costas and Angela Hassabis.[16] His father is a Greek Cypriot[17] and his mother is a Chinese Singaporean.[18] Demis grew up in North London.[19][20] In his early career he was a video game AI programmer and designer and an expert board games player.[19][21][22] A child prodigy in chess from the age of four,[23][24] Hassabis reached master standard at the age of 13 with an Elo rating of 2300 and captained many of the England junior chess teams.[25][26] He represented the University of Cambridge in the Oxford–Cambridge varsity chess matches of 1995,[27] 1996[28] and 1997,[29] winning a half blue.

    He first got interested in technology after buying his first computer in 1984, a ZX Spectrum 48K, funded from chess winnings. He taught himself how to program from books.[24] He subsequently wrote his first AI program on a Commodore Amiga to play the reversi board game.[30]

    Between 1988 and 1990 Hassabis was educated at Queen Elizabeth's School, Barnet, a boys' grammar school in North London.[citation needed] He was subsequently home-schooled by his parents for a year, before studying at the comprehensive school of Christ's College in East Finchley.[19] He completed his A-level exams two years early at 16.[31][32]

    Bullfrog Productions
    Asked by Cambridge University to take a gap year owing to his young age,[24] Hassabis began his computer games career at Bullfrog Productions after entering an Amiga Power "Win-a-job-at-Bullfrog" competition.[33] He began by playtesting on Syndicate[34] and then at 17 co-designing and lead-programming on the 1994 game Theme Park, with the game's designer Peter Molyneux.[35] Theme Park, a simulation video game, sold several million copies[26] and inspired a whole genre of simulation sandbox games. He earned enough from his gap year to pay his own way through university.[24]

    University of Cambridge
    Hassabis left Bullfrog to study at the Queens' College of the University of Cambridge, where he completed the Computer Science Tripos and graduated in 1997 with a double first.[26][36]
    """

    summary_template = """
    given the information {information} about a person, I want you to create:
    1. A short summary
    2. two interesting facts about the person
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    api_key = os.getenv("GOOGLE_GENAI_API_KEY")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=1.0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        # other params...
    )
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
