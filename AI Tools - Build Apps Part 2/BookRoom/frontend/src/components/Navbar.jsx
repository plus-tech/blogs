import React, { useState } from 'react';

const NAV_ITEMS = [
  { id: 'home', path: '/', label: 'ホーム' },
  { id: 'register', path: '/register', label: '宿泊登録' },
  { id: 'status', path: '/status', label: '宿泊状況照会' },
  { id: 'capacity', path: '/capacity', label: '定員設定' },
  { id: 'scenery', path: '/scenery', label: '周辺風景' },
];

export default function Navbar({ currentPage, onNavigate }) {
  const [menuOpen, setMenuOpen] = useState(false);

  const handleSelect = (item) => {
    onNavigate(item.id, item.path);
    setMenuOpen(false);
  };

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <button
          type="button"
          className="brand-btn"
          onClick={() => handleSelect(NAV_ITEMS[0])}
          aria-label="BookRoom ホームへ"
        >
          <span className="brand-mark" aria-hidden="true">BR</span>
          <span className="brand-name">BookRoom</span>
        </button>

        <button
          type="button"
          className="menu-toggle"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-expanded={menuOpen}
          aria-label="メニューを開く"
        >
          <span className="menu-toggle-bar" />
          <span className="menu-toggle-bar" />
          <span className="menu-toggle-bar" />
        </button>

        <nav className={`nav-links ${menuOpen ? 'open' : ''}`} aria-label="メインメニュー">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-link ${currentPage === item.id ? 'active' : ''}`}
              onClick={() => handleSelect(item)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </div>
    </header>
  );
}
