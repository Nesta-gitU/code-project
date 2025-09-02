# Search Engine Web App

## Overview
A responsive web frontend for the search engine with configurable search parameters and filtering capabilities.

## Structure
```
app/
├── backend/
│   ├── main.py (FastAPI application)
│   └── requirements.txt
├── frontend/
│   ├── index.html (responsive search interface)
│   └── static/
│       ├── css/style.css
│       └── js/app.js
└── CLAUDE.md
```

## Features
- **Search Interface**: Query input with configurable parameters
- **Filters**: Vegan, lactose-free, organic toggles + price range slider
- **Configuration**: Dropdown menus for retrieval_type, db_name, top_k, translate_query
- **Results Display**: Cards showing images, text, and metadata
- **Responsive Design**: Mobile-friendly layout

## Backend API
- `/search`: POST endpoint accepting query + filter parameters
- Returns filtered results from Qdrant database
- Reuses existing embedder utilities from ../src/

## Usage
1. Start backend: `cd backend && uvicorn main:app --reload`
2. Open `frontend/index.html` in browser
3. Configure search parameters and filters
4. View results with images and metadata

## Dependencies
- FastAPI for backend API
- Existing embedder utilities from src/
- Qdrant client for search
- Responsive CSS framework for frontend