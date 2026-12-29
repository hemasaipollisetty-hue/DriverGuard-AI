import React, { useState } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import Navbar from './components/Navbar';
import Admin from './pages/Admin';
import History from './pages/History';
import Login from './pages/Login';
import Monitor from './pages/Monitor';
import { getStoredUser, getToken } from './services/api';

function ProtectedRoute({ user, adminOnly = false, children }) {
  if (!user || !getToken()) {
    return <Navigate to="/login" replace />;
  }
  if (adminOnly && user.role !== 'admin') {
    return <Navigate to="/monitor" replace />;
  }
  return children;
}

export default function App() {
  const [user, setUser] = useState(() => (getToken() ? getStoredUser() : null));

  return (
    <div className="min-h-screen bg-cockpit-950 text-slate-100">
      {user && <Navbar user={user} onLogout={() => setUser(null)} />}
      <Routes>
        <Route
          path="/login"
          element={
            user ? (
              <Navigate to={user.role === 'admin' ? '/admin' : '/monitor'} replace />
            ) : (
              <Login onAuthSuccess={setUser} />
            )
          }
        />
        <Route
          path="/monitor"
          element={
            <ProtectedRoute user={user}>
              <Monitor />
            </ProtectedRoute>
          }
        />
        <Route
          path="/history"
          element={
            <ProtectedRoute user={user}>
              <History />
            </ProtectedRoute>
          }
        />
        <Route
          path="/admin"
          element={
            <ProtectedRoute user={user} adminOnly>
              <Admin />
            </ProtectedRoute>
          }
        />
        <Route
          path="*"
          element={<Navigate to={user ? '/monitor' : '/login'} replace />}
        />
      </Routes>
    </div>
  );
}
