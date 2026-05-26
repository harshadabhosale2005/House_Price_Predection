from flask import Flask, render_template, request
import pickle
import numpy as np
import os
import csv

app = Flask(__name__)

#Load AI model
with open('house_model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    #Collect data through the form
    area = float(request.form['area'])
    bedrooms = float(request.form['bhk'])
    bathroom = float(request.form['bathrooms'])
    
    # Predict price on AI model
    final_features = np.array([[area, bedrooms, bathroom]]) # २D ॲरे बनवला आहे
    prediction = model.predict(final_features)
    output = round(prediction[0], 2)
    
    # save user data in user_predictions.csv file
    csv_file = 'user_predictions.csv'
    file_exists = os.path.isfile(csv_file)
    
    with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Area', 'Bedrooms', 'Bathroom', 'Predicted_Price'])
        writer.writerow([area, bedrooms, bathroom, output])
    
    #show output
    return render_template('index.html', prediction_text=f'Estimated Price: ₹ {output:,.2f}')

if __name__ == "__main__":
    app.run(debug=True)
