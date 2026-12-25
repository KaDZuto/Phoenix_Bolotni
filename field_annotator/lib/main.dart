import 'package:material_ui/material_ui.dart';

import 'data/app_database.dart';
import 'screens/home_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await AppDatabase.instance.open();
  runApp(const FieldAnnotatorApp());
}

class FieldAnnotatorApp extends StatelessWidget {
  const FieldAnnotatorApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Phoenix Field Annotator',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorSchemeSeed: const Color(0xFF0B6E4F),
      ),
      home: const HomeScreen(),
    );
  }
}
