import './globals.css';
import Navbar from '../components/Navbar';

export const metadata = {
  title: 'BookRoom - 宿泊管理システム',
  description: 'Next.js と Oracle で構築した宿泊予約・照会システム BookRoom',
};

export const viewport = {
  width: 'device-width',
  initialScale: 1,
};

export default function RootLayout({ children }) {
  return (
    <html lang="ja">
      <body>
        <div className="app-shell">
          <Navbar />
          <main className="main-container">{children}</main>
          <footer className="app-footer">
            <p>© 2026 BookRoom 宿泊管理システム</p>
          </footer>
        </div>
      </body>
    </html>
  );
}
