/**
 * WatchNet API client.
 * All calls go through Vite's proxy to http://localhost:8000
 */
import axios from 'axios';

const BASE = '/api';

// Create axios instance
const api = axios.create({ baseURL: BASE });

// Attach JWT token to every request
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('watchnet_token');
  if (token) config.headers['Authorization'] = `Bearer ${token}`;
  return config;
});

// ---- Auth ----
export const login = (email, password) =>
  api.post('/auth/login', { email, password }).then(r => r.data);

export const register = (name, email, password) =>
  api.post('/auth/register', { name, email, password }).then(r => r.data);

export const getMe = () =>
  api.get('/auth/me').then(r => r.data);

export const getHealth = () =>
  api.get('/health').then(r => r.data);

// ---- Videos ----
export const uploadVideo = (formData, onProgress) =>
  api.post('/videos/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (e) => onProgress?.(Math.round((e.loaded * 100) / e.total)),
  }).then(r => r.data);

export const listVideos = () =>
  api.get('/videos').then(r => r.data);

export const getVideo = (id) =>
  api.get(`/videos/${id}`).then(r => r.data);

export const processVideo = (id) =>
  api.post(`/videos/${id}/process`).then(r => r.data);

export const deleteVideo = (id) =>
  api.delete(`/videos/${id}`);

// ---- Incidents ----
export const getStats = () =>
  api.get('/incidents/stats').then(r => r.data);

export const listIncidents = (params = {}) =>
  api.get('/incidents', { params }).then(r => r.data);

export const getIncident = (id) =>
  api.get(`/incidents/${id}`).then(r => r.data);

export const acknowledgeIncident = (id, notes = '') =>
  api.patch(`/incidents/${id}/ack`, { notes }).then(r => r.data);

// ---- URL helpers ----
export const evidenceUrl = (path) => path ? `/${path}` : null;
export const thumbnailUrl = (path) => path ? `/${path}` : null;
