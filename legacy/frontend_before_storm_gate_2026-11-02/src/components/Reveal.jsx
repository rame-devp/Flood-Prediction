import { useReveal } from "../hooks/useReveal.js";

/**
 * Fades/slides its children in when they scroll into view.
 * Renders a <div> by default; pass `as` to change the tag.
 */
export default function Reveal({ children, className = "", as: Tag = "div", delay = 0 }) {
  const [ref, visible] = useReveal();
  const style = delay ? { transitionDelay: `${delay}ms` } : undefined;
  return (
    <Tag
      ref={ref}
      style={style}
      className={`${className} transition-all duration-700 ease-out ${
        visible ? "translate-y-0 opacity-100" : "translate-y-6 opacity-0"
      }`}
    >
      {children}
    </Tag>
  );
}
