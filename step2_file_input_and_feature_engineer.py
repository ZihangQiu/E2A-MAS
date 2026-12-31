import textwrap

from agent import Agent


if __name__ == '__main__':
    
    system_prompt = textwrap.dedent("""
    You are tasked with generating a list object.
    Do not include any additional text or explanation. 
    Only output valid JSON in the following format.
    
    [value1, value2, ...]
    """)
    
    agent = Agent(
        system_prompt=system_prompt,
        functions=[],
        model_name="/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct"
    )
    
    agent.load() 
    
    response = agent.chat(
        textwrap.dedent("""
            Assume you are provided with a input file and several models to choose from. 
            Tell me the steps to train a deep learning model.
            Describe each step in less than 5 words with no additional text.
        """)
    )
    
    print(response)