/**
 * REVIEWGUARD - Main JavaScript
 * Professional UI interactions and API calls
 */

// ============================================================
// UTILITY FUNCTIONS
// ============================================================

function showAlert(message, type = 'info') {
    const alert = document.createElement('div');
    alert.className = `alert alert-${type} fade-in`;
    alert.innerHTML = `
        <i class="fas fa-${getAlertIcon(type)}"></i>
        <span>${message}</span>
    `;
    
    const content = document.querySelector('.content');
    if (content) {
        content.insertBefore(alert, content.firstChild);
        setTimeout(() => alert.remove(), 5000);
    }
}

function getAlertIcon(type) {
    const icons = {
        'info': 'info-circle',
        'success': 'check-circle',
        'warning': 'exclamation-triangle',
        'danger': 'exclamation-circle'
    };
    return icons[type] || 'info-circle';
}

function formatPercentage(value) {
    return (value * 100).toFixed(1) + '%';
}

function formatConfidence(value) {
    if (value > 0.8) return 'High';
    if (value > 0.6) return 'Moderate';
    return 'Low';
}

// ============================================================
// API FUNCTIONS
// ============================================================

async function predictReview(reviewData) {
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(reviewData)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Prediction failed');
        }

        return await response.json();
    } catch (error) {
        showAlert(error.message, 'danger');
        throw error;
    }
}

async function getPredictionHistory() {
    try {
        const response = await fetch('/api/history');
        if (!response.ok) throw new Error('Failed to load history');
        return await response.json();
    } catch (error) {
        showAlert(error.message, 'danger');
        return [];
    }
}

async function getStatistics() {
    try {
        const response = await fetch('/api/stats');
        if (!response.ok) throw new Error('Failed to load statistics');
        return await response.json();
    } catch (error) {
        showAlert(error.message, 'danger');
        return null;
    }
}

async function getHealth() {
    try {
        const response = await fetch('/api/health');
        if (!response.ok) throw new Error('Health check failed');
        return await response.json();
    } catch (error) {
        return { status: 'offline' };
    }
}

// ============================================================
// PAGE INITIALIZATION
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    initializeInteractions();
    initializeAnimations();
});

function initializeInteractions() {
    // Star rating interactions
    const stars = document.querySelectorAll('.star');
    stars.forEach(star => {
        star.addEventListener('mouseenter', function() {
            const rating = this.dataset.rating;
            stars.forEach(s => {
                s.style.color = s.dataset.rating <= rating ? 'var(--primary-color)' : 'var(--text-muted)';
                s.style.transform = 'scale(1.1)';
            });
        });
        
        star.addEventListener('mouseleave', function() {
            const selected = document.getElementById('rating').value;
            stars.forEach(s => {
                s.style.color = selected && s.dataset.rating <= selected ? 'var(--primary-color)' : 'var(--text-muted)';
                s.style.transform = 'scale(1)';
            });
        });
    });
}

function initializeAnimations() {
    // Fade in cards on load
    const cards = document.querySelectorAll('.card:not(.fade-in)');
    cards.forEach((card, index) => {
        card.classList.add('fade-in');
        card.style.animationDelay = `${index * 50}ms`;
    });
}

// ============================================================
// UTILITY
// ============================================================

// Smooth scrolling for navigation
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({ behavior: 'smooth' });
        }
    });
});

// Add keyboard shortcuts
document.addEventListener('keydown', (e) => {
    // Cmd/Ctrl + K for quick search
    if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        // TODO: Implement quick search
    }
});