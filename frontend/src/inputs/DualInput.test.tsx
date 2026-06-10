import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { DualInput } from "./DualInput";

describe("DualInput", () => {
  it("shows the textarea by default", () => {
    render(
      <DualInput
        kind="views"
        onParsed={vi.fn()}
        renderForm={() => <div>FORM</div>}
      />,
    );
    expect(screen.getByRole("textbox")).toBeDefined();
  });

  it("toggles to form mode", () => {
    render(
      <DualInput
        kind="views"
        onParsed={vi.fn()}
        renderForm={() => <div>FORM</div>}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /form/i }));
    expect(screen.getByText("FORM")).toBeDefined();
  });
});
