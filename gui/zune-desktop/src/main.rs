use eframe::egui;

#[derive(Default)]
struct ZuneApp;

impl eframe::App for ZuneApp {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(context, |ui| {
            ui.heading("Zune");
            ui.label("Your AI. Your machine. Your models.");
            ui.add_space(16.0);

            ui.group(|ui| {
                ui.heading("Model status");
                ui.label("No Zune model is loaded.");
                ui.label("The C# model runtime is under development.");
            });

            ui.add_space(8.0);
            ui.weak("Zune Desktop · 0.1.0-dev");
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "Zune",
        options,
        Box::new(|_creation_context| Ok(Box::<ZuneApp>::default())),
    )
}
