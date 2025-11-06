import streamlit as st
from transformers import pipeline

# Cache the model to load only once
@st.cache_resource
def load_model():
    return pipeline("text-generation", model="gpt2-large")

generator = load_model()

# Streamlit page setup
st.set_page_config(page_title="AI Short Story Generator", page_icon="🪄")

st.title("🪄 AI Short Story Generator")
st.write("Enter a topic and let AI turn it into a creative short story!")

# User inputs
prompt = st.text_area("Your Story Topic", "A lonely robot dreams of friendship...")
genre = st.selectbox("Choose a genre", ["Fantasy", "Sci-Fi", "Mystery", "Romance", "Horror", "Adventure"])
max_length = st.slider("Story Length", 50, 300, 150)  # min, max, default
temperature = st.slider("Creativity", 0.3, 1.0, 0.8)  # 0.3 = predictable, 1.0 = more imaginative

if st.button("Generate Story"):
    with st.spinner("Generating your story... ✨"):
        # Clean user input
        user_topic = prompt.strip()
        if not user_topic:
            user_topic = "A lonely robot dreams of friendship"

        # Convert topic into a story-start sentence
        story_start = f"Once upon a time, {user_topic}"

        # Combine genre and story start
        full_prompt = f"{genre} Story:\n{story_start} "

        # Generate story
        story = generator(
            full_prompt,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9,
            top_k=50  # reduces repetition
        )[0]['generated_text']

        # Display story
        st.subheader("✨ Your Story ✨")
        st.write(story)

        # Allow download as text file
        st.download_button("Download Story as Text", story, file_name="story.txt")
