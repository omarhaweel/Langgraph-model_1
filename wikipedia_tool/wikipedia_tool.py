from langchain_core.tools import tool
import requests

@tool
def get_wikipedia_summary(topic: str) -> str:
    """
    Get a Wikipedia summary about any topic, person, place, concept, or event.
    Use this for factual background information.
    """
    # Wikipedia REST API endpoint for page summaries
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ', '_')}"
    
    response = requests.get(url, headers={"User-Agent": "MyLangGraphAgent/1.0"})
    
    if response.status_code == 200:
        data = response.json()
        return f"""
Title: {data['title']}
Summary: {data['extract']}
URL: {data['content_urls']['desktop']['page']}
        """.strip()
    else:
        return f"No Wikipedia article found for '{topic}'. Try a different search term."
