import React, { useState, useEffect, useRef } from 'react';

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [sessionId] = useState(`session_${Math.random().toString(36).substr(2, 9)}`);
  
  const scrollRef = useRef(null);
  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSendMessage = async () => {
    if (!input.trim()) return;
    const userMsg = { text: input, sender: 'user' };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const response = await fetch('http://127.0.0.1:8000/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: input, session_id: sessionId }),
      });
      const data = await response.json();
      if (response.ok && data.answer) {
        setMessages(prev => [...prev, { text: data.answer, sender: 'bot' }]);
      } else {
        setMessages(prev => [...prev, { text: `Error: ${data?.detail || 'Server Issue'}`, sender: 'bot', isError: true }]);
      }
    } catch (error) {
      setMessages(prev => [...prev, { text: "Network error. Check backend.", sender: 'bot', isError: true }]);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const formData = new FormData();
    for (let file of e.target.files) formData.append('files', file);
    try {
      const res = await fetch('http://127.0.0.1:8000/upload', { method: 'POST', body: formData });
      if (res.ok) alert("Documents uploaded!");
    } catch (err) { alert("Upload error."); }
  };

  const handleClear = async () => {
    if (!window.confirm("Are you sure you want to clear all documents and history?")) return;
    try {
      const res = await fetch('http://127.0.0.1:8000/clear', { method: 'POST' });
      if (res.ok) {
        setMessages([]);
        alert("System Reset Successfully.");
      }
    } catch (err) {
      alert("Error clearing data.");
    }
  };

  return (
    <div className="max-w-3xl mx-auto h-screen flex flex-col bg-white font-sans">
      
      <header className="py-6 px-4 flex justify-between items-center border-b-2 border-gray-100">
        <h1 className="text-xl font-bold text-gray-900">Document Chat</h1>
        
        <div className="flex gap-2">
          {/* Clear Button */}
          <button 
            onClick={handleClear}
            className="border-2 border-gray-200 text-gray-600 px-4 py-2 rounded-md text-sm font-bold hover:bg-gray-50 transition"
          >
            CLEAR
          </button> 
          
          <label className="bg-black text-white px-4 py-2 rounded-md text-sm font-bold cursor-pointer hover:bg-gray-800 transition">
            UPLOAD PDF
            <input type="file" multiple className="hidden" onChange={handleFileUpload} />
          </label>
        </div>
      </header>

      <main className="flex-1 overflow-y-auto px-4 py-8 bg-gray-50">
        <div className="space-y-6">
          {messages.length === 0 && (
            <div className="text-center mt-20 text-gray-400 font-medium italic">
              Ready for your questions...
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`flex flex-col ${msg.sender === 'user' ? 'items-end' : 'items-start'}`}>
              <span className="text-xs font-bold text-gray-500 mb-1 px-1">
                {msg.sender === 'user' ? 'YOU' : 'AI ASSISTANT'}
              </span>
              <div className={`max-w-[85%] px-4 py-3 rounded-xl text-[15px] shadow-sm leading-snug
                ${msg.sender === 'user' 
                  ? 'bg-blue-600 text-white rounded-tr-none' 
                  : msg.isError 
                    ? 'bg-red-100 text-red-700 border border-red-200' 
                    : 'bg-white text-gray-800 border border-gray-200 rounded-tl-none'}`}>
                {msg.text}
              </div>
            </div>
          ))}
          
          {loading && (
            <div className="flex flex-col items-start animate-pulse">
              <span className="text-xs font-bold text-gray-400 mb-1 uppercase">AI Assistant</span>
              <div className="bg-white border border-gray-200 text-gray-500 px-4 py-3 rounded-xl rounded-tl-none text-sm">
                Thinking...
              </div>
            </div>
          )}
          <div ref={scrollRef} />
        </div>
      </main>

      <footer className="p-6 bg-white border-t-2 border-gray-100">
        <div className="flex gap-4 items-center bg-gray-100 p-3 rounded-xl border border-gray-300 focus-within:border-blue-400 transition-all">
          <input 
            className="flex-1 bg-transparent text-gray-900 outline-none text-md placeholder-gray-500"
            placeholder="Ask a question about your documents..."
            value={input} 
            onChange={(e) => setInput(e.target.value)} 
            onKeyDown={(e) => e.key === 'Enter' && handleSendMessage()}
          />
          <button 
            onClick={handleSendMessage} 
            className={`font-black transition-colors ${loading ? 'text-gray-400' : 'text-blue-600 hover:text-blue-800'}`}
            disabled={loading}
          >
            SEND
          </button>
        </div>
      </footer>
    </div>
  );
}

export default App;