import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import datetime
import re
from typing import Tuple, Dict, List
from google import genai
from google.genai import types

import json

# Database setup
def init_db():
    """Initialize SQLite database for storing ticket history"""
    conn = sqlite3.connect('tickets.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS tickets
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  date TEXT,
                  ticket_text TEXT,
                  category TEXT,
                  priority TEXT,
                  sentiment TEXT,
                  assigned_team TEXT,
                  suggested_reply TEXT)''')
    conn.commit()
    conn.close()

def save_ticket_to_db(ticket_data: Dict):
    """Save processed ticket to database"""
    conn = sqlite3.connect('tickets.db')
    c = conn.cursor()
    c.execute('''INSERT INTO tickets (date, ticket_text, category, priority, sentiment, assigned_team, suggested_reply)
                 VALUES (?, ?, ?, ?, ?, ?, ?)''',
              (ticket_data['date'], ticket_data['ticket_text'], ticket_data['category'],
               ticket_data['priority'], ticket_data['sentiment'], ticket_data['assigned_team'],
               ticket_data['suggested_reply']))
    conn.commit()
    conn.close()

def load_ticket_history() -> pd.DataFrame:
    """Load ticket history from database"""
    conn = sqlite3.connect('tickets.db')
    df = pd.read_sql_query("SELECT * FROM tickets ORDER BY date DESC", conn)
    conn.close()
    return df

def generate_sample_data():
    """Generate sample demo data if database is empty"""
    sample_tickets = [
        {
            'ticket_text': "I was charged twice for my subscription. Please refund the extra amount.",
            'category': 'Billing',
            'priority': 'High',
            'sentiment': 'Negative',
            'assigned_team': 'Finance',
            'suggested_reply': "I apologize for the inconvenience. I've identified the duplicate charge and processed a refund for £29.99. You should see the refund in your account within 3-5 business days."
        },
        {
            'ticket_text': "Can't log into my account. Password reset isn't working.",
            'category': 'Login Issue',
            'priority': 'Medium',
            'sentiment': 'Neutral',
            'assigned_team': 'Technical Support',
            'suggested_reply': "I'm sorry you're having trouble logging in. Please try clearing your browser cache and cookies, then attempt the password reset again. If that doesn't work, I can manually reset your password."
        },
        {
            'ticket_text': "The app crashes every time I try to upload a file.",
            'category': 'Technical Bug',
            'priority': 'High',
            'sentiment': 'Negative',
            'assigned_team': 'Technical Support',
            'suggested_reply': "Thank you for reporting this issue. This appears to be a bug in our file upload functionality. Our development team has been notified and is working on a fix. As a workaround, please try using a different browser or device."
        }
    ]

    for ticket in sample_tickets:
        ticket_data = ticket.copy()
        ticket_data['date'] = (datetime.datetime.now() - datetime.timedelta(days=len(sample_tickets) - sample_tickets.index(ticket))).strftime('%Y-%m-%d %H:%M:%S')
        save_ticket_to_db(ticket_data)

# Mock AI analysis functions
def analyze_ticket_mock(ticket_text: str) -> Tuple[str, str, str, str, str]:
    """
    Mock AI analysis using keyword-based logic
    Returns: (category, priority, sentiment, assigned_team, suggested_reply)
    """
    text_lower = ticket_text.lower()

    # Category detection
    if any(word in text_lower for word in ['charged', 'payment', 'refund', 'billing', 'invoice', 'charge']):
        category = 'Billing'
        assigned_team = 'Finance'
        if 'refund' in text_lower:
            suggested_reply = "I understand your concern about the billing issue. I've reviewed your account and processed the refund. You should receive confirmation via email within 24 hours."
        else:
            suggested_reply = "Thank you for bringing this billing matter to our attention. I've examined your account details and made the necessary adjustments."
    elif any(word in text_lower for word in ['login', 'password', 'access', 'account']):
        category = 'Login Issue'
        assigned_team = 'Technical Support'
        suggested_reply = "I apologize for the login difficulties you're experiencing. Please try resetting your password using the 'Forgot Password' link. If you continue to have issues, our technical team can assist you further."
    elif any(word in text_lower for word in ['broken', 'error', 'crash', 'bug', 'not working']):
        category = 'Technical Bug'
        assigned_team = 'Technical Support'
        suggested_reply = "Thank you for reporting this technical issue. Our engineering team has been notified and is investigating the problem. We'll provide an update as soon as possible."
    elif any(word in text_lower for word in ['feature', 'suggest', 'request', 'add']):
        category = 'Feature Request'
        assigned_team = 'Product Team'
        suggested_reply = "Thank you for your feature suggestion! We appreciate your input and will consider this for future development. Your feedback helps us improve our product."
    elif any(word in text_lower for word in ['complaint', 'unhappy', 'disappointed']):
        category = 'Complaint'
        assigned_team = 'Customer Service'
        suggested_reply = "I'm truly sorry to hear about your negative experience. We value your feedback and want to make this right. Please let me know how we can resolve this for you."
    else:
        category = 'General Inquiry'
        assigned_team = 'Customer Service'
        suggested_reply = "Thank you for reaching out to our support team. I've reviewed your inquiry and would be happy to assist you with this matter."

    # Priority detection
    angry_words = ['angry', 'frustrated', 'terrible', 'awful', 'hate', 'worst', 'urgent', 'emergency']
    if any(word in text_lower for word in angry_words) or 'crash' in text_lower:
        priority = 'High'
    elif len(ticket_text.split()) > 50 or 'important' in text_lower:
        priority = 'Medium'
    else:
        priority = 'Low'

    # Sentiment detection
    positive_words = ['great', 'excellent', 'amazing', 'love', 'wonderful', 'thank you']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'disappointed', 'frustrated']

    if any(word in text_lower for word in positive_words):
        sentiment = 'Positive'
    elif any(word in text_lower for word in negative_words) or any(word in text_lower for word in angry_words):
        sentiment = 'Negative' if priority == 'High' else 'Angry'
    else:
        sentiment = 'Neutral'

    return category, priority, sentiment, assigned_team, suggested_reply


def analyze_ticket_ai(ticket_text: str, api_key:str):
    
    client = genai.Client(api_key=api_key)
    prompt = f"""
    You are an AI support ticket assistant.

    Analyse the support ticket below.

    Return ONLY valid JSON.

    Required fields:
    - category
    - priority
    - sentiment
    - assigned_team
    - suggested_reply

    Categories:
    Billing
    Login Issue
    Technical Bug
    Feature Request
    Complaint
    General Inquiry

    Priorities:
    Low
    Medium
    High

    Sentiments:
    Positive
    Neutral
    Negative
    Angry

    Ticket:
    {ticket_text}
    """

    response = client.models.generate_content(
        model='gemini-2.5-flash-lite',
        contents=prompt
    )

    result = response.text.strip()

    start = result.find('{')
    end = result.rfind('}') + 1

    clean_json = result[start:end]

    data = json.loads(clean_json)

    return (data['category'], data['priority'], data['sentiment'], data['assigned_team'], data['suggested_reply'])
                      
def calculate_metrics(df: pd.DataFrame, manual_time_min: float, ai_time_sec: float, hourly_cost: float) -> Dict:
    """Calculate business metrics"""
    total_tickets = len(df)
    time_saved_per_ticket = (manual_time_min * 60 - ai_time_sec) / 3600  # hours
    total_hours_saved = time_saved_per_ticket * total_tickets
    monthly_cost_saved = total_hours_saved * hourly_cost * 30  # assuming 30 days
    high_priority_count = len(df[df['priority'] == 'High'])

    return {
        'total_tickets': total_tickets,
        'hours_saved': round(total_hours_saved, 2),
        'monthly_cost_saved': round(monthly_cost_saved, 2),
        'high_priority_tickets': high_priority_count
    }

def create_charts(df: pd.DataFrame):
    """Create Plotly charts for dashboard"""
    charts = {}

    if not df.empty:
        # Tickets by Category
        category_counts = df['category'].value_counts()
        charts['category'] = px.pie(category_counts, values=category_counts.values, names=category_counts.index,
                                   title="Tickets by Category")

        # Priority Breakdown
        priority_counts = df['priority'].value_counts()
        charts['priority'] = px.bar(priority_counts, x=priority_counts.index, y=priority_counts.values,
                                   title="Priority Breakdown", color=priority_counts.index)

        # Estimated Savings Over Time (mock data)
        dates = pd.date_range(start=datetime.datetime.now() - datetime.timedelta(days=30),
                             end=datetime.datetime.now(), freq='D')
        cumulative_savings = [i * 0.5 for i in range(len(dates))]  # Mock cumulative savings
        charts['savings'] = px.line(x=dates, y=cumulative_savings, title="Estimated Savings Over Time (£)")

    return charts

def main():
    """Main Streamlit application"""
    st.set_page_config(page_title="AI Support Ticket Triage Platform", layout="wide")

    # Initialize database
    init_db()

    # Check if database is empty and generate sample data
    #if load_ticket_history().empty:
    #    generate_sample_data()

    # Custom CSS for better styling
    st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
    }
    .sidebar .sidebar-content {
        background-color: #ffffff;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.title("🤖 AI Support Ticket Triage & Cost Reduction Platform")
    st.markdown("*Reduce manual triage time, improve response speed, lower support costs*")

    # Sidebar
    st.sidebar.title("⚙️ Configuration")

    # Navigation
    page = st.sidebar.radio("Navigation", ["Ticket Analysis", "Dashboard", "Ticket History"])

    # Settings
    st.sidebar.subheader("API & Cost Settings")
    api_key = st.sidebar.text_input("Gemini API Key (optional)", type="password",
                                   help="Leave empty to use mock AI logic")
    hourly_cost = st.sidebar.number_input("Hourly Support Staff Cost (£)", value=25.0, min_value=0.0, step=0.5)
    manual_time = st.sidebar.number_input("Manual Triage Time per Ticket (minutes)", value=15.0, min_value=0.0, step=0.5)
    ai_time = st.sidebar.number_input("AI Triage Time per Ticket (seconds)", value=30.0, min_value=0.0, step=1.0)

    # Main content based on page selection
    if page == "Ticket Analysis":
        st.header("🎫 Single Ticket Analysis")

        # Ticket input
        ticket_text = st.text_area("Paste customer support ticket here:", height=150,
                                  placeholder="Enter the customer's support ticket text...")

        if st.button("🔍 Analyze Ticket", type="primary"):
            if ticket_text.strip():
                with st.spinner("Analyzing ticket..."):
                    # Analyze ticket
                    try:
                        category, priority, sentiment, assigned_team, suggested_reply = analyze_ticket_ai(ticket_text, api_key)
                    except Exception as e:
                        st.error(f"Error analyzing ticket with AI: {str(e)}")
                        return
                   
                    # Display results
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Category", category)
                    with col2:
                        st.metric("Priority", priority)
                    with col3:
                        st.metric("Sentiment", sentiment)
                    with col4:
                        st.metric("Assigned Team", assigned_team)

                    st.subheader("💬 Suggested Professional Reply")
                    st.text_area("Suggested Response:", value=suggested_reply, height=100, disabled=True)

                    # Save to database
                    ticket_data = {
                        'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'ticket_text': ticket_text,
                        'category': category,
                        'priority': priority,
                        'sentiment': sentiment,
                        'assigned_team': assigned_team,
                        'suggested_reply': suggested_reply
                    }
                    save_ticket_to_db(ticket_data)

                    st.success("✅ Ticket analyzed and saved to history!")
            else:
                st.error("Please enter a ticket text to analyze.")

    elif page == "Dashboard":
        st.header("📊 Dashboard & Metrics")

        # Load data
        df = load_ticket_history()

        if not df.empty:
            # Calculate metrics
            metrics = calculate_metrics(df, manual_time, ai_time, hourly_cost)

            # Metric cards
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Tickets Processed", metrics['total_tickets'])
            with col2:
                st.metric("Estimated Hours Saved", f"{metrics['hours_saved']}h")
            with col3:
                st.metric("Est. Monthly Cost Saved", f"£{metrics['monthly_cost_saved']}")
            with col4:
                st.metric("High Priority Tickets", metrics['high_priority_tickets'])

            # Charts
            charts = create_charts(df)

            if 'category' in charts:
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(charts['category'], use_container_width=True)
                with col2:
                    st.plotly_chart(charts['priority'], use_container_width=True)

            if 'savings' in charts:
                st.plotly_chart(charts['savings'], use_container_width=True)
        else:
            st.info("No tickets processed yet. Analyze some tickets to see metrics!")

    elif page == "Ticket History":
        st.header("📋 Ticket History")

        df = load_ticket_history()

        if not df.empty:
            # Display table
            st.dataframe(df[['date', 'ticket_text', 'category', 'priority', 'assigned_team']],
                        use_container_width=True)

            # CSV Download
            csv = df.to_csv(index=False)
            st.download_button("📥 Download as CSV", csv, "ticket_history.csv", "text/csv")
        else:
            st.info("No tickets in history yet.")

    # CSV Upload section (available on all pages)
    st.sidebar.subheader("📤 Bulk Upload")
    uploaded_file = st.sidebar.file_uploader("Upload CSV with tickets", type=['csv'])

    if uploaded_file is not None:
        try:
            csv_df = pd.read_csv(uploaded_file)
            if 'ticket_text' in csv_df.columns:
                st.sidebar.success(f"Found {len(csv_df)} tickets to process")

                if st.sidebar.button("🚀 Process All Tickets"):
                    progress_bar = st.sidebar.progress(0)
                    status_text = st.sidebar.empty()

                    processed_count = 0
                    for _, row in csv_df.iterrows():
                        ticket_text = str(row['ticket_text'])
                        if ticket_text.strip():
                            category, priority, sentiment, assigned_team, suggested_reply = analyze_ticket_mock(ticket_text)

                            ticket_data = {
                                'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                'ticket_text': ticket_text,
                                'category': category,
                                'priority': priority,
                                'sentiment': sentiment,
                                'assigned_team': assigned_team,
                                'suggested_reply': suggested_reply
                            }
                            save_ticket_to_db(ticket_data)

                            processed_count += 1
                            progress_bar.progress(processed_count / len(csv_df))
                            status_text.text(f"Processed {processed_count}/{len(csv_df)} tickets")

                    st.sidebar.success(f"✅ Successfully processed {processed_count} tickets!")
                    st.rerun()
            else:
                st.sidebar.error("CSV must contain a 'ticket_text' column")
        except Exception as e:
            st.sidebar.error(f"Error processing CSV: {str(e)}")

if __name__ == "__main__":
    main()
