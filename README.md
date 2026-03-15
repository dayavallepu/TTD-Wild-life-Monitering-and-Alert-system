# TTD Wildlife Monitoring System

A real-time wildlife detection and monitoring system built with Flask and YOLOv9 for Tirumala Tirupati Devasthanams (TTD) to ensure pilgrim safety by detecting dangerous animals on pilgrimage routes.

## Features

- **Real-time Animal Detection**: Uses YOLOv9 model to detect elephants, tigers, lions, bears, foxes, and humans in real-time via webcam
- **User Authentication**: Secure login and registration system with password hashing
- **Alert System**: Audio and visual alerts for detected animals with different severity levels
- **Dashboard**: Comprehensive monitoring dashboard with detection statistics
- **Analytics**: Historical data analysis and detection logs
- **Safety Guidelines**: Information pages for pilgrim safety
- **Detection Control**: Ability to start/stop detection and adjust settings

## Screenshots

### Home Page
![Home Page](Screenshots/Home.png)

### Dashboard
![Dashboard](Screenshots/Dashboard.png)

*Note: To add screenshots, create a `screenshots/` folder in the project root and save your home page and dashboard screenshots as `home_page.png` and `dashboard.png` respectively.*

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam (for live detection)
- Windows/Linux/Mac OS

### Dependencies
Install the required packages using pip:

```bash
pip install flask werkzeug ultralytics opencv-python numpy
```

## Project Structure

```
├── app.py                 # Main Flask application
├── best.pt               # Trained YOLOv9 model weights
├── users.db              # SQLite database (auto-created)
├── README.md             # Project documentation
├── screenshots/          # Screenshots for documentation
│   ├── home_page.png     # Home page screenshot
│   └── dashboard.png     # Dashboard screenshot
├── static/
│   ├── alerts/           # Alert audio files (.mp3)
│   └── uploads/          # Uploaded files directory
└── templates/
    ├── base.html         # Base template
    ├── index.html        # Home page
    ├── login.html        # Login page
    ├── register.html     # Registration page
    ├── dashboard.html    # Main dashboard
    ├── detection.html    # Live detection page
    ├── analytics.html    # Analytics page
    ├── about_ttd.html    # About TTD page
    └── safety_guidelines.html # Safety guidelines
```

## Usage

1. **Setup the Environment**:
   ```bash
   # Clone or download the project
   cd path/to/project

   # Install dependencies
   pip install flask werkzeug ultralytics opencv-python numpy
   ```

2. **Prepare Alert Audio Files**:
   Place corresponding .mp3 files in the `static/alerts/` directory for each alert type defined in `alert_messages`.

3. **Run the Application**:
   ```bash
   python app.py
   ```

4. **Access the Application**:
   Open your web browser and go to `http://localhost:5000`

5. **Register/Login**:
   - Create a new account or login with existing credentials
   - Access the dashboard for monitoring

6. **Live Detection**:
   - Navigate to the Detection page
   - Ensure your webcam is connected
   - Start detection to begin real-time monitoring

## Configuration

### Alert Messages
Customize alert messages in `app.py` under the `alert_messages` dictionary. Each key corresponds to an alert type with a matching .mp3 file in `static/alerts/`.

### Detection Settings
- **Confidence Threshold**: Currently set to 0.25 (adjustable in code)
- **Detection Interval**: Processes every 3rd frame for performance
- **Alert Cooldown**: 3 seconds between repeated alerts

### Model Configuration
The system uses a YOLOv9 model (`best.pt`) trained to detect:
- Bear (class 0)
- Humans (class 1)
- Tiger (class 2)
- Elephant (class 3)
- Fox (class 4)
- Lion (class 5)

## API Endpoints

- `GET /` - Home page
- `GET/POST /register` - User registration
- `GET/POST /login` - User login
- `GET /dashboard` - Main dashboard
- `GET /detection` - Live detection page
- `GET /video_feed` - Video stream with detection
- `GET /analytics` - Analytics and logs
- `POST /toggle_detection` - Start/stop detection
- `GET /get_alerts` - Get current alerts (JSON)
- `GET /get_stats` - Get detection statistics (JSON)

## Database

The application uses SQLite (`users.db`) with two main tables:
- `users`: User account information
- `detection_logs`: Historical detection records

## Safety Features

- **Multi-level Alerts**: Warning, Alert, and Red Alert levels
- **Audio Notifications**: MP3 alerts for different animal types
- **Real-time Monitoring**: Continuous video analysis
- **Detection Logging**: All detections are recorded with timestamps
- **User Authentication**: Secure access control

## Troubleshooting

### Camera Issues
- Ensure webcam is properly connected
- Check camera permissions
- Try different camera indices (0 or 1)

### Model Loading Errors
- Verify `best.pt` file exists in the root directory
- Ensure ultralytics is properly installed
- Check Python version compatibility

### Audio Alerts Not Playing
- Ensure .mp3 files exist in `static/alerts/`
- Check browser audio permissions
- Verify file naming matches alert message keys

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is developed for Tirumala Tirupati Devasthanams for wildlife monitoring and pilgrim safety.

## Contact

For support or inquiries, please contact the development team.
