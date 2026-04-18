const API_URL = 'http://localhost:8000';

async function predictSingle() {
    const weatherData = getWeatherData();
    
    showLoading('Making prediction with best model...');
    
    try {
        const response = await fetch(`${API_URL}/predict/random_forest`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(weatherData)
        });
        
        const result = await response.json();
        displaySingleResult(result);
    } catch (error) {
        showError('Error making prediction: ' + error.message);
    }
}

async function predictAllModels() {
    const weatherData = getWeatherData();
    
    showLoading('Getting predictions from all models...');
    
    try {
        const response = await fetch(`${API_URL}/predict/all`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(weatherData)
        });
        
        const result = await response.json();
        displayAllModelsResult(result);
    } catch (error) {
        showError('Error getting predictions: ' + error.message);
    }
}

function getWeatherData() {
    return {
        temperature: parseFloat(document.getElementById('temperature').value),
        humidity: parseFloat(document.getElementById('humidity').value),
        pressure: parseFloat(document.getElementById('pressure').value),
        wind_speed: parseFloat(document.getElementById('wind_speed').value),
        cloud_cover: parseFloat(document.getElementById('cloud_cover').value),
        visibility: parseFloat(document.getElementById('visibility').value),
        dew_point: parseFloat(document.getElementById('dew_point').value),
        precipitation: parseFloat(document.getElementById('precipitation').value)
    };
}

function displaySingleResult(result) {
    const container = document.getElementById('results-container');
    const willRain = result.will_rain;
    const probability = result.probability.rain * 100;
    
    const resultHTML = `
        <div class="result-card ${willRain ? 'rain' : 'no-rain'}">
            <div class="result-header">
                <div class="result-title">
                    🌤️ ${result.model.toUpperCase()} Prediction
                </div>
                <div class="result-badge ${willRain ? 'badge-rain' : 'badge-no-rain'}">
                    ${willRain ? '🌧️ Will Rain' : '☀️ No Rain'}
                </div>
            </div>
            <div class="probability-bar">
                <div class="probability-fill" style="width: ${probability}%">
                    ${probability.toFixed(1)}%
                </div>
            </div>
            <div class="result-details">
                <p><strong>Confidence:</strong> ${probability.toFixed(2)}%</p>
                <p><strong>Timestamp:</strong> ${new Date(result.timestamp).toLocaleString()}</p>
                <p><strong>Input Parameters:</strong></p>
                <ul>
                    <li>Temperature: ${result.input_data.temperature}°C</li>
                    <li>Humidity: ${result.input_data.humidity}%</li>
                    <li>Pressure: ${result.input_data.pressure} hPa</li>
                    <li>Wind Speed: ${result.input_data.wind_speed} km/h</li>
                    <li>Cloud Cover: ${result.input_data.cloud_cover}%</li>
                    <li>Precipitation: ${result.input_data.precipitation} mm</li>
                </ul>
            </div>
        </div>
    `;
    
    container.innerHTML = resultHTML;
}

function displayAllModelsResult(result) {
    const container = document.getElementById('results-container');
    
    let modelsHTML = '<div class="result-card">';
    modelsHTML += '<h3>📊 Ensemble Prediction Results</h3>';
    modelsHTML += `<div class="result-badge ${result.ensemble.will_rain ? 'badge-rain' : 'badge-no-rain'}" style="margin: 10px 0;">
        Ensemble: ${result.ensemble.will_rain ? '🌧️ Will Rain' : '☀️ No Rain'} (${(result.ensemble.probability * 100).toFixed(1)}%)
    </div>`;
    modelsHTML += '<h4>Individual Model Predictions:</h4>';
    
    for (const [model, prediction] of Object.entries(result.individual_predictions)) {
        const prob = result.individual_probabilities[model].rain * 100;
        modelsHTML += `
            <div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 5px;">
                <strong>${model.replace('_', ' ').toUpperCase()}:</strong>
                ${prediction ? '🌧️ Rain' : '☀️ No Rain'}
                <div class="probability-bar" style="margin-top: 5px;">
                    <div class="probability-fill" style="width: ${prob}%; background: ${prediction ? '#ff6b6b' : '#51cf66'}">
                        ${prob.toFixed(1)}%
                    </div>
                </div>
            </div>
        `;
    }
    
    modelsHTML += '</div>';
    container.innerHTML = modelsHTML;
}

async function testWithRandomData() {
    // Generate random realistic weather data
    const randomData = {
        temperature: (Math.random() * 50 - 10).toFixed(1),
        humidity: (Math.random() * 100).toFixed(1),
        pressure: (Math.random() * 70 + 980).toFixed(1),
        wind_speed: (Math.random() * 30).toFixed(1),
        cloud_cover: (Math.random() * 100).toFixed(1),
        visibility: (Math.random() * 20).toFixed(1),
        dew_point: (Math.random() * 40 - 15).toFixed(1),
        precipitation: (Math.random() * 50).toFixed(1)
    };
    
    // Fill the input fields with random data
    document.getElementById('temperature').value = randomData.temperature;
    document.getElementById('humidity').value = randomData.humidity;
    document.getElementById('pressure').value = randomData.pressure;
    document.getElementById('wind_speed').value = randomData.wind_speed;
    document.getElementById('cloud_cover').value = randomData.cloud_cover;
    document.getElementById('visibility').value = randomData.visibility;
    document.getElementById('dew_point').value = randomData.dew_point;
    document.getElementById('precipitation').value = randomData.precipitation;
    
    // Automatically predict
    await predictSingle();
}

async function loadModelStats() {
    const container = document.getElementById('model-stats');
    container.innerHTML = '<div class="loading">Loading model statistics...</div>';
    
    try {
        const response = await fetch(`${API_URL}/models`);
        const models = await response.json();
        
        let statsHTML = '<div class="model-stats-grid">';
        
        for (const model of models.models) {
            const modelInfo = await fetch(`${API_URL}/model-info/${model}`);
            const info = await modelInfo.json();
            
            statsHTML += `
                <div class="model-stat-card">
                    <h4>${model.replace('_', ' ').toUpperCase()}</h4>
                    <p><strong>Type:</strong> ${info.model_type}</p>
                    <p><strong>Features:</strong> ${info.features.length}</p>
                    <p><strong>Status:</strong> ${info.is_fitted ? '✅ Trained' : '❌ Not trained'}</p>
                </div>
            `;
        }
        
        statsHTML += '</div>';
        container.innerHTML = statsHTML;
    } catch (error) {
        container.innerHTML = '<div class="error">Error loading model statistics: ' + error.message + '</div>';
    }
}

function clearResults() {
    const container = document.getElementById('results-container');
    container.innerHTML = '<div class="placeholder"><p>Enter weather parameters and click a prediction button</p></div>';
}

function showLoading(message) {
    const container = document.getElementById('results-container');
    container.innerHTML = `<div class="loading">${message}</div>`;
}

function showError(message) {
    const container = document.getElementById('results-container');
    container.innerHTML = `<div class="result-card" style="border-left-color: #dc3545;">
        <div class="result-header">
            <div class="result-title">❌ Error</div>
        </div>
        <p>${message}</p>
    </div>`;
}

// Auto-load model stats on page load
window.addEventListener('DOMContentLoaded', () => {
    loadModelStats();
});

// Add input validation
const inputs = document.querySelectorAll('input');
inputs.forEach(input => {
    input.addEventListener('change', () => {
        let value = parseFloat(input.value);
        const min = parseFloat(input.min) || -Infinity;
        const max = parseFloat(input.max) || Infinity;
        
        if (value < min) input.value = min;
        if (value > max) input.value = max;
    });
});