from evaluator.feedback import FeedbackGenerator

feedback_generator = FeedbackGenerator()

feedback = feedback_generator.generate_feedback(
    prompt="golden retriever playing in park",
    image_path="images/image1.png"
)

print(feedback)