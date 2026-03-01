#!/usr/bin/env python
# coding: utf-8

# In[25]:


from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,START,END
from dotenv import load_dotenv
from typing import TypedDict
import os


# creating a state class

# In[26]:


class blog_state(TypedDict):
    topic:str
    outline:str
    blog:str


# loading AI Model(LLM)

# In[27]:


load_dotenv()
api = os.getenv("OPENROUTER_API_KEY")
llm = ChatOpenAI(
    model = 'openai/gpt-oss-120b:free',
    api_key=api,
    base_url='https://openrouter.ai/api/v1'
)


# creating func() for generating outtline of blog and actual blog

# In[28]:


def create_outline(state:blog_state)->blog_state:
    topic = state['topic']
    prompt = f'Generate a blog outline for the give topic {topic}' 
    final_outline = llm.invoke(prompt).content
    state['outline'] = final_outline
    return state

def create_blog(state:blog_state)->blog_state:
    topic = state['topic']
    outline = state['outline']
    prompt = f'Generate a detailed blog on the given topic {topic} based on the give blog outline {outline}'
    final = llm.invoke(prompt).content
    state['blog'] = final
    return state


# defining state & adding nodes, edges for the graphs

# In[29]:


graph = StateGraph(blog_state)
graph.add_node("create_outline",create_outline)
graph.add_node("create_blog",create_blog)

graph.add_edge(START,'create_outline')
graph.add_edge('create_outline','create_blog')
graph.add_edge('create_blog',END)

workflow = graph.compile()


# In[31]:


initial_state = {'topic':'Rise of ai in india'}
ans = workflow.invoke(initial_state)
print(ans)


# In[32]:


print(ans['outline'])


# In[33]:


print(ans['blog'])

