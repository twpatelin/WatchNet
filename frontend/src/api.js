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

// Clear expired/invalid JWT sessions cleanly on 401 so stale tokens return to Sign In
api.interceptors.response.use(
  (res) => res,
  (error) => {
    const status = error?.response?.status;
    const url = error?.config?.url || '';
    if (status === 401 && !url.includes('/auth/login') && !url.includes('/auth/register')) {
      localStorage.removeItem('watchnet_token');
      localStorage.removeItem('watchnet_user');
      window.dispatchEvent(new Event('watchnet:unauthorized'));
    }
    return Promise.reject(error);
  }
);

// ---- Auth ----
export const login = (email, password) =>
  api.post('/auth/login', { email, password }).then(r => r.data);

export const register = (name, email, password, mobileNumber = '') =>
  api.post('/auth/register', { name, email, password, mobile_number: mobileNumber }).then(r => r.data);

export const updateMobileNumber = (mobileNumber) =>
  api.put('/auth/mobile', { mobile_number: mobileNumber }).then(r => r.data);

export const getMe = () =>
  api.get('/auth/me').then(r => r.data);

export const getHealth = () =>
  api.get('/health').then(r => r.data);

// ---- Critical SMS Notifications ----
export const getSmsStatus = (limit = 10) =>
  api.get('/notifications/sms/status', { params: { limit } }).then(r => r.data);

export const testSmsAlert = () =>
  api.post('/notifications/sms/test').then(r => r.data);

// ---- Evidence Storage Management ----
export const listEvidence = (params = {}) =>
  api.get('/evidence', { params }).then(r => r.data);

export const deleteEvidence = (paths) =>
  api.post('/evidence/delete', { paths }).then(r => r.data);

export const deleteAllEvidence = () =>
  api.post('/evidence/delete-all').then(r => r.data);

export const evidenceFileUrl = (relPath) => {
  if (!relPath) return null;
  const token = localStorage.getItem('watchnet_token') || '';
  return `/api/evidence/file?path=${encodeURIComponent(relPath)}&token=${token}`;
};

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

export const processVideo = (id, testMode) =>
  api.post(`/videos/${id}/process`, null, {
    params: testMode ? { test_mode: testMode } : {},
  }).then(r => r.data);

export const deleteVideo = (id) =>
  api.delete(`/videos/${id}`);

// ---- Incidents ----
export const getStats = (params = { scope: 'operational' }) =>
  api.get('/incidents/stats', { params }).then(r => r.data);

export const listIncidents = (params = {}) =>
  api.get('/incidents', { params: { scope: 'operational', ...params } }).then(r => r.data);

export const getIncident = (id) =>
  api.get(`/incidents/${id}`).then(r => r.data);

export const acknowledgeIncident = (id, notes = '') =>
  api.patch(`/incidents/${id}/ack`, { notes }).then(r => r.data);

// ---- URL helpers ----
export const evidenceUrl = (path) => path ? `/${path}` : null;
export const thumbnailUrl = (path) => path ? `/${path}` : null;
export const videoUrl = (path, incidentId = null) => {
  if (incidentId) {
    const token = localStorage.getItem('watchnet_token') || '';
    return `/api/incidents/${incidentId}/video?token=${token}`;
  }
  return path ? `/${path}` : null;
};
export const downloadEvidenceUrl = (incidentId, raw = false) => {
  const token = localStorage.getItem('watchnet_token') || '';
  return `/api/incidents/${incidentId}/evidence/download?raw=${raw}&token=${token}`;
};
export const downloadVideoUrl = (incidentId) => {
  const token = localStorage.getItem('watchnet_token') || '';
  return `/api/incidents/${incidentId}/video/download?token=${token}`;
};

// ---- Live Cameras ----
export const listCameras = (params = { operational_only: true }) =>
  api.get('/live/cameras', { params }).then(r => r.data);

export const updateCamera = (camName, cfg) =>
  api.put(`/live/cameras/${camName}`, cfg).then(r => r.data);

export const updateCameraZone = (camName, polygon) =>
  api.put(`/live/cameras/${camName}/zone`, { polygon }).then(r => r.data);

export const testCamera = (camName, payload) => {
  const body = typeof payload === 'string' ? { url: payload } : (payload || {});
  return api.post(`/live/cameras/${camName}/test`, body).then(r => r.data);
};

export const rotateCamera = (camName, rotation = null, step = null) => {
  const body = {};
  if (rotation !== null && rotation !== undefined) body.rotation = rotation;
  if (step !== null && step !== undefined) body.step = step;
  return api.post(`/live/cameras/${camName}/rotate`, body).then(r => r.data);
};

export const getAvailableWebcams = () =>
  api.get('/live/webcams').then(r => r.data);

export const discoverLocalCameras = () =>
  api.post('/live/discover').then(r => r.data);

export const startCamera = (camName, payload) => {
  const body = typeof payload === 'string' ? { source_url: payload } : (payload || {});
  return api.post(`/live/cameras/${camName}/start`, body).then(r => r.data);
};

export const stopCamera = (camName) =>
  api.post(`/live/cameras/${camName}/stop`).then(r => r.data);

export const snapshotUrl = (camName) => {
  const token = localStorage.getItem('watchnet_token') || '';
  return `/api/live/cameras/${camName}/snapshot?token=${token}`;
};

export const streamUrl = (camName) => {
  const token = localStorage.getItem('watchnet_token') || '';
  return `/api/live/cameras/${camName}/stream?token=${token}`;
};

/** Build a WebSocket URL for the live event stream. */
export const cameraWsUrl = (camName) => {
  const token = localStorage.getItem('watchnet_token') || '';
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}/api/live/cameras/${camName}/ws?token=${token}`;
};

/** POST raw JPEG bytes for the laptop webcam push. */
export const pushWebcamFrame = (camName, jpegBlob) => {
  const token = localStorage.getItem('watchnet_token') || '';
  return fetch(`/api/live/cameras/${camName}/frame`, {
    method: 'POST',
    headers: {
      'Content-Type': 'image/jpeg',
      'Authorization': `Bearer ${token}`,
    },
    body: jpegBlob,
  }).then(r => r.ok ? r.json() : Promise.reject(r.statusText));
};
