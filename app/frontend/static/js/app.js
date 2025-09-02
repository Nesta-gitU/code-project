class SearchApp {
    constructor() {
        this.apiUrl = 'http://localhost:8000';
        this.init();
    }

    init() {
        this.bindEvents();
        this.initializePriceRange();
    }

    bindEvents() {
        const searchForm = document.getElementById('searchForm');
        searchForm.addEventListener('submit', (e) => this.handleSearch(e));

        // Price range event listeners
        const priceMin = document.getElementById('priceMin');
        const priceMax = document.getElementById('priceMax');
        
        priceMin.addEventListener('input', () => this.updatePriceLabels());
        priceMax.addEventListener('input', () => this.updatePriceLabels());
    }

    initializePriceRange() {
        this.updatePriceLabels();
    }

    updatePriceLabels() {
        const priceMin = document.getElementById('priceMin');
        const priceMax = document.getElementById('priceMax');
        const priceMinValue = document.getElementById('priceMinValue');
        const priceMaxValue = document.getElementById('priceMaxValue');

        let minVal = parseInt(priceMin.value);
        let maxVal = parseInt(priceMax.value);

        // Ensure min is not greater than max
        if (minVal >= maxVal) {
            minVal = maxVal - 1;
            priceMin.value = minVal;
        }

        priceMinValue.textContent = minVal;
        priceMaxValue.textContent = maxVal;
    }

    async handleSearch(e) {
        e.preventDefault();
        
        const searchData = this.getSearchData();
        
        this.showSearchStatus();
        this.hideResults();
        this.hideError();

        try {
            const response = await fetch(`${this.apiUrl}/search`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(searchData)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            this.displayResults(data);
            
        } catch (error) {
            console.error('Search error:', error);
            this.showError('Failed to perform search. Please check if the backend server is running.');
        } finally {
            this.hideSearchStatus();
        }
    }

    getSearchData() {
        const query = document.getElementById('query').value;
        const translateQuery = document.getElementById('translateQuery').checked;
        const retrievalType = document.getElementById('retrievalType').value;
        const dbName = document.getElementById('dbName').value;
        const topK = parseInt(document.getElementById('topK').value);

        // Get filter values
        const filterVegan = this.getFilterValue('filterVegan');
        const filterLacFree = this.getFilterValue('filterLacFree');
        const filterOrganic = this.getFilterValue('filterOrganic');

        // Get price range
        const priceMin = parseInt(document.getElementById('priceMin').value);
        const priceMax = parseInt(document.getElementById('priceMax').value);

        const searchData = {
            query,
            translate_query: translateQuery,
            retrieval_type: retrievalType,
            db_name: dbName,
            top_k: topK
        };

        // Only add filters if they are enabled
        if (filterVegan !== null) searchData.filter_vegan = filterVegan;
        if (filterLacFree !== null) searchData.filter_lacFree = filterLacFree;
        if (filterOrganic !== null) searchData.filter_organic = filterOrganic;

        // Only add price filters if they're not at default values
        if (priceMin > 0) searchData.price_min = priceMin;
        if (priceMax < 100) searchData.price_max = priceMax;

        return searchData;
    }

    getFilterValue(filterId) {
        const filterElement = document.getElementById(filterId);
        if (!filterElement.checked) return null;
        return true; // For now, we only support filtering for true values
    }

    showSearchStatus() {
        document.getElementById('searchStatus').style.display = 'block';
        document.getElementById('searchBtn').disabled = true;
        document.getElementById('searchBtn').innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Searching...';
    }

    hideSearchStatus() {
        document.getElementById('searchStatus').style.display = 'none';
        document.getElementById('searchBtn').disabled = false;
        document.getElementById('searchBtn').innerHTML = '<i class="fas fa-search me-2"></i>Search';
    }

    displayResults(data) {
        const resultsHeader = document.getElementById('resultsHeader');
        const resultsContainer = document.getElementById('resultsContainer');
        const noResults = document.getElementById('noResults');

        if (data.results && data.results.length > 0) {
            // Show results header
            document.getElementById('displayQuery').textContent = data.query;
            document.getElementById('resultCount').textContent = data.total_results;
            resultsHeader.style.display = 'block';

            // Clear previous results
            resultsContainer.innerHTML = '';

            // Display results
            data.results.forEach(result => {
                const resultCard = this.createResultCard(result);
                resultsContainer.appendChild(resultCard);
            });

            noResults.style.display = 'none';
        } else {
            // No results found
            resultsHeader.style.display = 'none';
            noResults.style.display = 'block';
        }
    }

    createResultCard(result) {
        const col = document.createElement('div');
        col.className = 'col-lg-6 col-md-12';

        const badges = [];
        if (result.vegan) badges.push('<span class="badge badge-vegan"><i class="fas fa-leaf me-1"></i>Vegan</span>');
        if (result.lacFree) badges.push('<span class="badge badge-lactose-free"><i class="fas fa-ban me-1"></i>Lactose Free</span>');
        if (result.organic) badges.push('<span class="badge badge-organic"><i class="fas fa-seedling me-1"></i>Organic</span>');

        col.innerHTML = `
            <div class="result-card">
                ${result.image_url ? `<img src="${result.image_url}" alt="Food image" class="result-image" onerror="this.style.display='none'">` : ''}
                <div class="result-content">
                    <div class="d-flex justify-content-between align-items-start mb-2">
                        <div class="result-title flex-grow-1">${result.text_field}</div>
                        <span class="result-score ms-2">Score: ${result.score.toFixed(3)}</span>
                    </div>
                    <div class="result-price">$${result.price.toFixed(2)}</div>
                    <div class="result-badges">
                        ${badges.join('')}
                    </div>
                </div>
            </div>
        `;

        return col;
    }

    showError(message) {
        const errorMessage = document.getElementById('errorMessage');
        const errorText = document.getElementById('errorText');
        errorText.textContent = message;
        errorMessage.style.display = 'block';
    }

    hideError() {
        document.getElementById('errorMessage').style.display = 'none';
    }

    hideResults() {
        document.getElementById('resultsHeader').style.display = 'none';
        document.getElementById('noResults').style.display = 'none';
        document.getElementById('resultsContainer').innerHTML = '';
    }
}

// Initialize the app when the DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new SearchApp();
});