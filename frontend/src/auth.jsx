import React, { createContext, useContext, useEffect, useState } from 'react';
import * as API from './api';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  // On mount, try to restore session from localStorage
  useEffect(() => {
    const token = localStorage.getItem('watchnet_token');
    const saved = localStorage.getItem('watchnet_user');
    if (token && saved) {
      try {
        setUser(JSON.parse(saved));
      } catch {
        // ignore corrupt data
      }
    }
    setLoading(false);

    const onUnauthorized = () => {
      setUser(null);
    };
    window.addEventListener('watchnet:unauthorized', onUnauthorized);
    return () => window.removeEventListener('watchnet:unauthorized', onUnauthorized);
  }, []);

  const login = async (email, password) => {
    const data = await API.login(email, password);
    localStorage.setItem('watchnet_token', data.access_token);
    localStorage.setItem('watchnet_user', JSON.stringify(data.user));
    setUser(data.user);
  };

  const logout = () => {
    localStorage.removeItem('watchnet_token');
    localStorage.removeItem('watchnet_user');
    setUser(null);
  };

  const refreshUser = (nextUser) => {
    if (!nextUser) return;
    localStorage.setItem('watchnet_user', JSON.stringify(nextUser));
    setUser(nextUser);
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, logout, refreshUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);

export const isAdmin = (user) => user?.role === 'admin';
export const isOperator = (user) => user?.role === 'admin' || user?.role === 'operator';
