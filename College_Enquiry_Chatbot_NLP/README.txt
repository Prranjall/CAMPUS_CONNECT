CAMPUSCONNECT - MULTI-COLLEGE ENQUIRY CHATBOT

SETUP (Windows / VS Code)
1. Open this project folder in VS Code.
2. Open Terminal > New Terminal.
3. Activate your existing environment, if you have one:
   .venv\Scripts\Activate.ps1
4. Install dependencies:
   python -m pip install -r requirements.txt
5. Run:
   python -m streamlit run app.py

FEATURES
- Select between GGITS, Global Engineering College and Shri Ram Institute of Technology.
- College-specific Admissions, Courses, Fees, Scholarships, Hostel, Placements, Facilities, About and Contact sections.
- NLP FAQ chatbot using TF-IDF and cosine similarity.
- Quick enquiry buttons, college comparison and directory.

DATA
- data/colleges.json contains the college profiles.
- Edit this JSON file to update details.
- Fees and other changing information are not guessed; the app directs students to official contacts when exact current figures are not verified.

IMPORTANT
This is an academic prototype. Check all details against the colleges' latest official notices before real-world use.
