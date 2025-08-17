import streamlit as st
import requests
from newspaper import Article
from langchain.schema import HumanMessage
from langchain.chat_models import ChatOpenAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="News Summarizer",
    page_icon="📰",
    layout="centered"
)

# Title and description
st.title("📰 AI News Summarizer")
st.markdown("Enter a news article URL and get an AI-powered summary!")

# Initialize session state for storing summaries
if 'summaries' not in st.session_state:
    st.session_state.summaries = []

# Check for API key
api_key = os.getenv('OPENAI_API_KEY')
if not api_key:
    st.error("⚠️ Please set your OPENAI_API_KEY in the .env file")
    st.stop()

# Initialize the model
@st.cache_resource
def init_model():
    return ChatOpenAI(model_name="gpt-4", temperature=0)

# Function to fetch and parse article
def fetch_article(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/89.0.4389.82 Safari/537.36'
    }

    try:
        session = requests.Session()
        response = session.get(url, headers=headers, timeout=10)

        if response.status_code == 200:
            article = Article(url)
            article.download()
            article.parse()
            return article
        else:
            return None
    except Exception as e:
        st.error(f"Error fetching article: {e}")
        return None

# Function to generate summary
def generate_summary(article, summary_type="paragraph"):
    chat = init_model()

    if summary_type == "paragraph":
        template = """You are a very good assistant that summarizes online articles.

Here's the article you want to summarize.

==================
Title: {article_title}

{article_text}
==================

Write a concise summary of the previous article.
"""
    else:  # bullet points
        template = """You are an advanced AI assistant that summarizes online articles into bulleted lists.

Here's the article you need to summarize.

==================
Title: {article_title}

{article_text}
==================

Now, provide a summarized version of the article in a bulleted list format.
"""

    prompt = template.format(article_title=article.title, article_text=article.text)
    messages = [HumanMessage(content=prompt)]

    try:
        summary = chat(messages)
        return summary.content
    except Exception as e:
        st.error(f"Error generating summary: {e}")
        return None

# Main app interface
st.markdown("---")

# Input section
col1, col2 = st.columns([3, 1])
with col1:
    article_url = st.text_input(
        "Enter Article URL:",
        placeholder="https://example.com/article",
        help="Paste the URL of the news article you want to summarize"
    )
with col2:
    summary_type = st.selectbox(
        "Summary Format:",
        ["Paragraph", "Bullet Points"],
        help="Choose how you want the summary formatted"
    )

# Summarize button
if st.button("🚀 Summarize Article", type="primary", use_container_width=True):
    if article_url:
        with st.spinner("📖 Reading article..."):
            article = fetch_article(article_url)

        if article:
            st.success("✅ Article fetched successfully!")

            # Display article info
            with st.expander("📄 Article Details", expanded=True):
                st.subheader(article.title)
                st.caption(f"URL: {article_url}")

                # Show first 500 characters of article
                preview_text = article.text[:500] + "..." if len(article.text) > 500 else article.text
                st.text_area("Article Preview:", preview_text, height=150, disabled=True)

            with st.spinner("🤖 Generating summary..."):
                summary = generate_summary(
                    article,
                    summary_type="bullet" if summary_type == "Bullet Points" else "paragraph"
                )

            if summary:
                st.success("✅ Summary generated!")

                # Display summary
                st.markdown("### 📝 Summary")

                # Style the summary box
                if summary_type == "Bullet Points":
                    st.markdown(summary)
                else:
                    st.info(summary)

                # Store in session state
                st.session_state.summaries.append({
                    'title': article.title,
                    'url': article_url,
                    'summary': summary,
                    'type': summary_type
                })

                # Download button for summary
                st.download_button(
                    label="📥 Download Summary",
                    data=f"Title: {article.title}\n\nURL: {article_url}\n\nSummary:\n{summary}",
                    file_name=f"summary_{article.title[:30]}.txt",
                    mime="text/plain"
                )
        else:
            st.error("❌ Could not fetch the article. Please check the URL and try again.")
    else:
        st.warning("⚠️ Please enter a URL first!")

# History section (optional - shows recent summaries)
if st.session_state.summaries:
    st.markdown("---")
    st.markdown("### 📚 Recent Summaries")

    for i, item in enumerate(reversed(st.session_state.summaries[-3:])):  # Show last 3
        with st.expander(f"{item['title'][:50]}..." if len(item['title']) > 50 else item['title']):
            st.caption(f"URL: {item['url']}")
            st.caption(f"Format: {item['type']}")
            st.markdown(item['summary'])

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p style='color: gray;'>Built with Streamlit, LangChain, and OpenAI GPT-4</p>
    </div>
    """,
    unsafe_allow_html=True
)
