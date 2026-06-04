import streamlit as st
from main import run_rag

st.set_page_config(
    page_title = "RAG Resreach Assistant",
    page_icon = "🧠",
    layout = "centered",
    initial_sidebar_state = "collapsed"

)


st.markdown("""
<style>
   
.stApp {
    background:
    radial-gradient(circle at top left,
    #24103b 0%,
    #0d0d14 35%,
    #06060a 100%);
}

/* Main title */

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: white;
    text-align: center;
    margin-top: 30px;
}

/* Subtitle */

.subtitle {
    text-align: center;
    color: #b9b9c9;
    font-size: 18px;
    margin-bottom: 40px;
}


/* Glass cards */

.glass-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 18px;
    padding: 25px;
    margin-top: 15px;
    box-shadow: 0px 8px 25px rgba(0,0,0,0.35);
}

/* Section headings */

.section-title {
    color: #c6a5ff;
    font-size: 22px;
    font-weight: bold;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html= True)



with st.sidebar:
    st.title("🧠 ResearchRAG")

    st.caption("AI research assistant powered by RAG.")

    st.divider()

    st.write("### Tech Stack")

    st.write("**Backend**")
    st.caption("Python + OpenAI ")

    st.write("**Retrieval**")
    st.caption("Embeddings + Cosine Similarity")

    st.write("**UI**")
    st.caption("Streamlit")

    st.divider()

    st.caption("Built as a portfolio RAG assistant.")

st.markdown(
    "<div class='main-title'>🧠 RAG Research Assistant</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Ask grounded questions from your research notes.</div>",
    unsafe_allow_html=True
)

left_col, right_col = st.columns([1.5, 1])



user_question = st.text_input(                              # displays question on webpage
    "Enter your research question:",
    placeholder= "e.g., What is machine learning?")

generate_button = st.button(
    "Generate Answer",
    use_container_width=True
)


if generate_button:                          #creates [ generate answer ] button, runs if the following code follows

    if user_question.strip() == "":                               # removes unwanted spaces, like trim(), 
        st.warning("Please enter a question first.")              # shows warning mssg if no question is entered

    else:                                                         # runs if user entered a question

        st.markdown("## 📝 Answer")
        with st.container(border=True):
            with st.spinner ("Generating answer..."):                 #shows loading animation (while backend works)
            
                answer, top_chunks = run_rag(user_question)          # sends question to backend and gets answer + chunks 
            
            st.write(answer)                                      # final generated RAG answer 

        st.subheader("📖 Retrieved Context")                      # title for Retrieved chunks

        for index, (chunk, score) in enumerate(top_chunks, start=1):               #adds number to the chunks      
            with st.expander(f"Source {index} · Similarity {score:.4f}"):          #creates expandable dropdown for chunk score 

                st.write(chunk)                               # displays retrieved chunk text 



        st.markdown("<br>", unsafe_allow_html=True)

        st.divider()

        st.caption("Built with Python • Streamlit • OpenAI • Embeddings • Cosine Similarity")

                    
