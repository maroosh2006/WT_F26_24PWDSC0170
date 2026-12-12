'use strict';

const initialEvents = [
  { id: 'e1', name: 'Sunday in the Garden', date: '2027-01-17', description: 'Slow things down with coffee, fresh pastries, and a little time among the flowers.' },
  { id: 'e2', name: 'Studio After Hours', date: '2027-01-24', description: 'An open studio evening with local makers, good music, and something new around every corner.' },
  { id: 'e3', name: 'The Long Table', date: '2027-02-06', description: 'A shared supper celebrating seasonal ingredients and the people who bring them to life.' },
  { id: 'e4', name: 'Summer Sounds', date: '2026-07-12', description: 'An outdoor evening of live music, friends, and one last song before the stars come out.' }
];

const storageKey = 'event-horizon-events-v1';
const eventList = document.querySelector('#event-list');
const eventForm = document.querySelector('#event-form');
const searchInput = document.querySelector('#search-input');
const emptyState = document.querySelector('#empty-state');
const formMessage = document.querySelector('#form-message');
const eventCount = document.querySelector('#event-count');
let events = loadEvents();

document.querySelector('#current-year').textContent = new Date().getFullYear();

function loadEvents() {
  try {
    const saved = localStorage.getItem(storageKey);
    return saved ? JSON.parse(saved) : [...initialEvents];
  } catch {
    return [...initialEvents];
  }
}

function saveEvents() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(events));
  } catch {
    // The event list still works for this visit if browser storage is unavailable.
  }
}

function formatDate(dateString) {
  const [year, month, day] = dateString.split('-').map(Number);
  return new Date(year, month - 1, day).toLocaleDateString(undefined, {
    month: 'long', day: 'numeric', year: 'numeric'
  });
}

function renderEvents() {
  const query = searchInput.value.trim().toLocaleLowerCase();
  const visibleEvents = [...events]
    .sort((a, b) => a.date.localeCompare(b.date))
    .filter(event => `${event.name} ${event.date}`.toLocaleLowerCase().includes(query));

  eventList.replaceChildren();
  eventCount.textContent = String(visibleEvents.length);
  emptyState.hidden = visibleEvents.length !== 0;

  for (const event of visibleEvents) {
    const card = document.createElement('article');
    card.className = 'event-card';
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const [year, month, day] = event.date.split('-').map(Number);
    const eventDay = new Date(year, month - 1, day);
    if (eventDay < today) card.classList.add('past');

    const date = document.createElement('div');
    date.className = 'card-date';
    date.textContent = formatDate(event.date);
    const title = document.createElement('h3');
    title.textContent = event.name;
    const description = document.createElement('p');
    description.textContent = event.description;
    const footer = document.createElement('div');
    footer.className = 'card-footer';
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'delete-button';
    remove.textContent = 'Remove event ×';
    remove.setAttribute('aria-label', `Remove ${event.name}`);
    remove.addEventListener('click', () => {
      events = events.filter(item => item.id !== event.id);
      saveEvents();
      renderEvents();
    });

    footer.append(remove);
    card.append(date, title, description, footer);
    eventList.append(card);
  }
}

searchInput.addEventListener('input', renderEvents);
eventForm.addEventListener('submit', event => {
  event.preventDefault();
  const formData = new FormData(eventForm);
  const name = String(formData.get('name') || '').trim();
  const date = String(formData.get('date') || '');
  const description = String(formData.get('description') || '').trim();

  if (!name || !date || !description) {
    formMessage.textContent = 'Please fill in all three fields before adding your event.';
    return;
  }
  formMessage.textContent = '';
  events.push({ id: (globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`), name, date, description });
  saveEvents();
  eventForm.reset();
  renderEvents();
  document.querySelector('#events').scrollIntoView({ behavior: 'smooth', block: 'start' });
});

// Let visitors jump to the search box with Ctrl/Cmd + K.
document.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    searchInput.focus();
  }
});

renderEvents();
