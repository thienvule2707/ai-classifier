import gradio as gr

from ai_analysis import Analyzer

analyzer = Analyzer()  # load the model once at startup


def classify(text):
    return analyzer.sentiment_analysis(text)


# Blocks stacks everything in one column; gr.Interface splits input/output side by side on wide screens
with gr.Blocks(title="Sentiment Classifier") as demo:
    gr.Markdown("# Sentiment Classifier")
    sentence = gr.Textbox(label="Sentence")
    result = gr.Textbox(label="Result")
    with gr.Row():
        gr.ClearButton([sentence, result])
        submit = gr.Button("Submit", variant="primary")

    submit.click(classify, sentence, result)
    sentence.submit(classify, sentence, result)  # Enter also submits

demo.launch()
