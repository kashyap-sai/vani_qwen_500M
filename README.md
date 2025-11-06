# Vaani-AI Multi-Domain Conversational Agent

A sophisticated conversational AI agent built with LangGraph that handles multiple domains including transactions, personal loans, bank account opening, life insurance, and vehicle insurance.

## 🏗️ Architecture

The system uses a **5-domain routing architecture** with the following components:

- **LangGraph workflow** with intelligent routing
- **Google Gemini AI** for language processing
- **FAISS vector database** for document retrieval
- **ClickHouse** for session management and transaction data
- **FastAPI server** for handling chat requests

## 🎯 Domains

1. **Normal** - Transaction queries and general support
2. **Personal Loan** - Loan eligibility, EMIs, application process
3. **Bank Opening** - Account onboarding, KYC, document requirements
4. **Life Insurance** - Policy details, premiums, coverage information
5. **Vehicle Insurance** - Quotes, renewals, claims guidance

## 📁 Project Structure

```
vani_domain_expansion/
├── guide_docs/                          # SOP documents
│   ├── Selling_Personal_Loan_.pdf
│   ├── Selling_Life_Insurance_.pdf
│   ├── Selling_Vehicle_Insurance_.pdf
│   └── Opening_New_Account_.pdf
├── agent.py                             # Main LangGraph agent
├── server.py                            # FastAPI server
├── tools.py                             # ClickHouse transaction tools
├── system_message.py                    # System prompts
├── preprocess_*.py                      # Preprocessing scripts
├── *_context.py                         # Context loading modules
├── summarise.py                         # Session summarization
└── requirements.txt                     # Dependencies
```

## 🚀 Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Environment Setup
Create a `.env` file with:
```env
GOOGLE_API_KEY=your_google_api_key
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=8123
```

### 3. Preprocess SOP Documents
```bash
python preprocess_all.py
```

This will generate:
- `guidelines_index.faiss` & `guidelines_chunks.pkl`
- `Opening_New_Account_.faiss` & `Opening_New_Account_.pkl`
- `personal_loan_index.faiss` & `personal_loan_chunks.pkl`
- `life_insurance_index.faiss` & `life_insurance_chunks.pkl`
- `vehicle_insurance_index.faiss` & `vehicle_insurance_chunks.pkl`

### 4. Start the Server
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

## 🔄 Workflow

### Router Classification
Every incoming message is classified into one of 5 domains using:
1. **Deterministic heuristics** (keywords/phrases)
2. **LLM fallback** when heuristics are insufficient

### Domain Handling
Each domain loads its specific SOP as authoritative context:
- **Normal**: Uses ClickHouse tools for transaction queries
- **Personal Loan**: Uses Personal Loan SOP
- **Bank Opening**: Uses Bank Opening SOP  
- **Life Insurance**: Uses Life Insurance SOP
- **Vehicle Insurance**: Uses Vehicle Insurance SOP

### Options Loop
After each domain completes:
1. Present options menu to user
2. Route back to router based on user choice
3. Continue until user says "bye" or similar

### Termination & Summarization
- Session marked as "done" when user terminates
- Automatic summarization and storage in ClickHouse
- Memory context updated for future sessions

## 📡 API Endpoints

### POST /chat
Handle chat interactions with the agent.

**Request Body:**
```json
{
  "google_user_id": "user123",
  "email": "user@example.com", 
  "name": "John Doe",
  "text": "I need help with a personal loan"
}
```

**Response:**
```json
{
  "reply": "I'd be happy to help you with personal loans...",
  "latency": 1.234
}
```

## 🔧 Configuration

### Router Keywords
The system uses deterministic keyword matching for fast routing:

- **Normal**: transaction, payment, refund, status, merchant, amount
- **Personal Loan**: loan, personal loan, emi, interest, eligibility
- **Bank Opening**: account, open account, kyc, document, savings
- **Life Insurance**: life insurance, life policy, premium, coverage
- **Vehicle Insurance**: vehicle insurance, car insurance, renewal, claim

### Context Loading
Each domain loads its SOP context at runtime:
- System context (global)
- Guidelines context (customer service)
- Domain-specific SOP context
- Memory context (session history)

## 🧪 Testing

### Local Development
- System works without ClickHouse for development
- Mock transaction data available for testing
- All preprocessing can be run locally

### Production Deployment
- Requires ClickHouse for full functionality
- Deploy to server branch for end-to-end testing
- Background summarizer runs every 30 seconds

## 📊 Session Management

### ClickHouse Schema
```sql
CREATE TABLE vani_sessions (
    session_id String,
    username String,
    created_at DateTime,
    last_active_at DateTime,
    messages Array(String),
    history String
)
```

### Memory Management
- Sessions automatically summarized after 1 minute of inactivity
- Memory context preserved between sessions
- Conversation history stored in ClickHouse

## 🔍 Troubleshooting

### Common Issues
1. **Missing embeddings**: Run `python preprocess_all.py`
2. **ClickHouse connection**: Check host/port in `.env`
3. **API key issues**: Verify `GOOGLE_API_KEY` in `.env`

### Logs
- Router decisions logged with domain classification
- Session summarization status logged
- Error handling for missing context files

## 🚀 Deployment

1. Push changes to server branch
2. Run preprocessing on server
3. Start FastAPI server with uvicorn
4. Background summarizer starts automatically

## 📝 Notes

- SOP documents are cached at runtime for performance
- Local development works without ClickHouse
- Production requires ClickHouse for full functionality
- Router uses deterministic heuristics first, LLM fallback second 