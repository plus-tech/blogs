import React, { useEffect, useState } from 'react';
import Navbar from './components/Navbar';
import HomePage from './pages/HomePage';
import RegisterPage from './pages/RegisterPage';
import StatusPage from './pages/StatusPage';
import CapacityPage from './pages/CapacityPage';
import SceneryPage from './pages/SceneryPage';

function resolvePageFromPath(pathname) {
  if (pathname === '/register') return 'register';
  if (pathname === '/status') return 'status';
  if (pathname === '/capacity') return 'capacity';
  if (pathname === '/scenery') return 'scenery';
  return 'home';
}

export default function App() {
  const [currentPage, setCurrentPage] = useState(() =>
    resolvePageFromPath(window.location.pathname)
  );

  useEffect(() => {
    const onPopState = () => {
      setCurrentPage(resolvePageFromPath(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const handleNavigate = (pageId, path) => {
    if (window.location.pathname !== path) {
      window.history.pushState({}, '', path);
    }
    setCurrentPage(pageId);
  };

  return (
    <div className="app-shell">
      <Navbar currentPage={currentPage} onNavigate={handleNavigate} />

      <main className="main-container">
        {currentPage === 'home' && <HomePage onNavigate={handleNavigate} />}
        {currentPage === 'register' && <RegisterPage onNavigate={handleNavigate} />}
        {currentPage === 'status' && <StatusPage />}
        {currentPage === 'capacity' && <CapacityPage />}
        {currentPage === 'scenery' && <SceneryPage />}
      </main>

      <footer className="app-footer">
        <p>© 2026 BookRoom 宿泊管理システム</p>
      </footer>
    </div>
  );
}
