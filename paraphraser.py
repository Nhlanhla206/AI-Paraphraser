from transformers import pipeline

# --------------------------------------------------------------------------------------------------------------
# --- Hugging Face AI Paraphraser ---
paraphraser = pipeline("text2text-generation", model="ramsrigouthamg/t5_paraphraser")

def polish_sentence(sentence):
    """Polish sentence using AI model for grammar/readability."""
    result = paraphraser(
        f"paraphrase: {sentence} </s>",
        max_new_tokens=60,
        num_return_sequences=1,
        do_sample=False  # deterministic output
    )
    text = result[0]['generated_text']
    # Remove duplicate segments if repeated
    text = '. '.join(dict.fromkeys(text.split('. ')))
    return text.strip()

# --------------------------------------------------------------------------------------------------------------
# --- Main Loop ---
print("Welcome to the AI Paraphraser!")
while True:
    text = input("\nEnter a sentence to paraphrase: ").strip()
    if not text:
        print("Please enter a valid sentence.")
        continue

    # Direct AI paraphrase only
    ai_paraphrase = polish_sentence(text)

    # Display results
    print("\nOriginal:", text)
    print("AI-paraphrased:", ai_paraphrase)

    # Ask if user wants to continue
    choice = input("\nDo you want to paraphrase another sentence? (y/n): ").strip().lower()
    if choice != 'y':
        print("Exiting paraphraser. Goodbye!")
        break
