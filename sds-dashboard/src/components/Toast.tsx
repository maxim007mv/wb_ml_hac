import { useState, useEffect, useCallback } from "react";

interface ToastData {
  id: number;
  message: string;
  type: "success" | "info" | "error";
}

let toastId = 0;

// Simple event emitter for toast
const listeners: Set<(t: ToastData) => void> = new Set();

export function showToast(message: string, type: "success" | "info" | "error" = "success") {
  const toast: ToastData = { id: ++toastId, message, type };
  listeners.forEach((fn) => fn(toast));
}

export function ToastContainer() {
  const [toasts, setToasts] = useState<ToastData[]>([]);

  const addToast = useCallback((t: ToastData) => {
    setToasts((prev) => [...prev, t]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((x) => x.id !== t.id));
    }, 4000);
  }, []);

  useEffect(() => {
    listeners.add(addToast);
    return () => { listeners.delete(addToast); };
  }, [addToast]);

  return (
    <div className="fixed bottom-6 right-6 z-[100] flex flex-col gap-3 pointer-events-none">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`
            pointer-events-auto
            animate-slide-up
            px-5 py-3 rounded-lg shadow-2xl shadow-black/40
            border text-sm font-medium max-w-sm
            ${
              t.type === "success"
                ? "bg-emerald-950/90 border-emerald-700/40 text-emerald-300"
                : t.type === "error"
                  ? "bg-red-950/90 border-red-700/40 text-red-300"
                  : "bg-indigo-950/90 border-indigo-700/40 text-indigo-300"
            }
          `}
        >
          {t.message}
        </div>
      ))}
    </div>
  );
}
