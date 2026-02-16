from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

yield_model = joblib.load('models/yield_model.pkl')
disease_model = joblib.load('models/disease_model.pkl')
fert_model = joblib.load('models/fertilizer_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/yield', methods=['GET','POST'])
def yield_pred():
    if request.method == 'POST':
        rain = float(request.form['rain'])
        pest = float(request.form['pest'])
        temp = float(request.form['temp'])
        pred = yield_model.predict([[rain, pest, temp]])[0]
        return render_template('yield_prediction.html', result=round(pred,2))
    return render_template('yield_prediction.html')

@app.route('/disease', methods=['GET','POST'])
def disease_pred():
    if request.method == 'POST':
        rain = float(request.form['rain'])
        hum = float(request.form['humidity'])
        temp = float(request.form['temp'])
        crop = int(request.form['crop'])
        pred = disease_model.predict([[crop, rain, hum, temp]])[0]
        return render_template('disease_prediction.html', result=pred)
    return render_template('disease_prediction.html')

@app.route('/fertilizer', methods=['GET','POST'])
def fertilizer():
    if request.method == 'POST':
        soil = int(request.form['soil'])
        crop = int(request.form['crop'])
        rain = float(request.form['rain'])
        n, p, k = fert_model.predict([[soil, crop, rain]])[0]
        return render_template('fertilizer_recommendation.html', n=n, p=p, k=k)
    return render_template('fertilizer_recommendation.html')

@app.route('/pesticide', methods=['GET','POST'])
def pesticide():
    result = None
    if request.method == 'POST':
        year = int(request.form['year'])
        df = pd.read_csv('dataset/pesticides.csv')
        data = df[df['Year'] == year]
        result = data.iloc[0]['Value'] if not data.empty else "No data available"
    return render_template('pesticide.html', result=result)

@app.route('/rainfall', methods=['GET','POST'])
def rainfall():
    result = None
    if request.method == 'POST':
        year = int(request.form['year'])
        df = pd.read_csv('dataset/rainfall.csv')
        data = df[df['Year'] == year]
        result = data.iloc[0]['average_rain_fall_mm_per_year'] if not data.empty else "No data available"
    return render_template('rainfall.html', result=result)

@app.route('/temperature', methods=['GET','POST'])
def temperature():
    result = None
    if request.method == 'POST':
        year = int(request.form['year'])
        df = pd.read_csv('dataset/temp.csv')
        data = df[df['year'] == year]
        result = data.iloc[0]['avg_temp'] if not data.empty else "No data available"
    return render_template('temperature.html', result=result)

@app.route('/crop', methods=['GET', 'POST'])
def crop_recommendation():
    result = None

    if request.method == 'POST':
        soil = request.form['soil']
        season = request.form['season']
        rainfall = float(request.form['rainfall'])

        # Simple rule-based logic (safe & working)
        if soil == "Black" and season == "Kharif" and rainfall > 800:
            result = "Rice"
        elif soil == "Red" and season == "Rabi":
            result = "Wheat"
        elif soil == "Sandy" and rainfall < 600:
            result = "Groundnut"
        else:
            result = "Maize"

    return render_template('crop_recommendation.html', result=result)

@app.route('/farmer-connect')
def farmer_connect():
    return render_template('farmer_connect.html')

if __name__ == '__main__':
    app.run(debug=True)
