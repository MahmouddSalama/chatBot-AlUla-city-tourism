import load_model as lm
from flask import Flask,request,jsonify

app=Flask(__name__)

@app.route('/')
def home():
	return "Hello world"

@app.route('/predict',methods=['POST'])
def predict():
	txt=request.form.get('txt')
	res=lm.chatbot_response(txt)
	return jsonify({'text':str(res),'uid':"bot"})



if __name__ =='__main__':
	app.run(debug=True, port=5000)