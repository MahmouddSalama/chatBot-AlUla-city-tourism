import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Embedding, Bidirectional, Concatenate
import joblib 
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vocab_size=913
max_seq_length=99
tokenizer=joblib.load("tokenizer")
vectorizer=joblib.load('vectorizer')

def load_model():
    encoder_input = Input(shape=(None,))
    encoder_embedding = Embedding(vocab_size, 256)(encoder_input)
    encoder_gru = Bidirectional(GRU(256, return_state=True, dropout=0.2))
    encoder_outputs, forward_h, backward_h = encoder_gru(encoder_embedding)
    encoder_state = Concatenate()([forward_h, backward_h]) 

    decoder_input = Input(shape=(None,))
    decoder_embedding = Embedding(vocab_size, 256)(decoder_input)
    decoder_gru = GRU(512, return_sequences=True, return_state=True, dropout=0.2)
    decoder_output, _ = decoder_gru(decoder_embedding, initial_state=encoder_state)
    decoder_dense = Dense(vocab_size, activation='softmax')
    output = decoder_dense(decoder_output)

    model = Model([encoder_input, decoder_input], output)

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    model.load_weights("model.h5")
    
    return model

model=load_model()

def chatbot_response2(input_text):
    input_seq = tokenizer.texts_to_sequences([input_text])
    padded_input_seq = tf.keras.preprocessing.sequence.pad_sequences(input_seq, maxlen=max_seq_length, padding='post')
    response_seq = model.predict([padded_input_seq, padded_input_seq])
    answer = np.argmax(response_seq, axis=-1)
   
    response_text = tokenizer.sequences_to_texts(answer)[0]
   
    return response_text


question_vectors = joblib.load("question_vectors")
def chatbot_response(user_question, similarity_threshold=0.7):
    if (user_question=="مرحبا"):
        return " 😊 مرحباً : أنا شات بوت متخصص فى الرد على أسالتكم المتعلقة بمدينة العلا "
    elif  (user_question =="السلام عليكم"):
        return "اهلن معك شات بوت سماء العلا كيف يمكنني خدمتك"
    
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, question_vectors).flatten()
    best_match_index = np.argmax(similarities)
    best_match_score = similarities[best_match_index]
    
    
    if best_match_score > similarity_threshold:
       return chatbot_response2(user_question)
    else:
        return "عذراً : أنا لا أفهم سؤالك , من فضلك اسألنى سؤال متعلق بمدينة العلا"
    



