from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def main():
    information = """
    I'm Jayanth an AI & Machine Learning undergraduate who enjoys turning
    curiosity into code and data into insight. Currently pursuing my
    B.Tech in Computer Science (AIML) at VNR Vignana Jyothi Institute
    of Engineering and Technology, I'm focused on building strong
    foundations in intelligent, data-driven systems-the kind designed to
    work beyond theory and textbooks
    """

    summary_template = """
    Given the information below, write a one-line summary of 10 to 12 words.
    Return ONLY the summary sentence—no intro text, quotes, or markdown formatting.
    Information:
    {information}
    """
    
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],template=summary_template
    )
    
    chain = summary_prompt_template | llm

    result = chain.invoke(
        input={"information":information}
    )

    print(result.text)

    


if __name__== "__main__":
    main()